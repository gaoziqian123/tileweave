"""Host check of the blocks of tw_derive nest.py / rowvec.py (2026-12-22 derive-highlevel): HexTile -> C -> gcc with the plain-C registers (check_host.py: guards, races
between threads, inputs unchanged).  Every reference is float64 NumPy written from the mathematics (np.linalg.inv, np.exp of the exact difference, np.cumsum), NOT
from the generated code nor from the hand-written kernels.  Inputs: the operators' own normal and stress inputs (check_ops.py / check_gdn3.py chunks) pushed
through the steps before the block in float64 and rounded to the buffer type; made-up formulas (g_*): other shapes, names and expressions.

    check_high.py <problem> <source.py>       prints the result as JSON"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_host as CH   # noqa: E402
import check_ops as CO    # noqa: E402
from problems import lang  # noqa: E402
import check_gdn3 as G3   # noqa: E402

f16, f32, d = np.float16, np.float32, np.float64
RT, CT = CO.RT, CO.CT
rowt = lambda x: CH.tiles(np.ascontiguousarray(x))
ALL = {}          # problem -> dict(alloc = [(name, shape, dtype, layout)], call = arguments, cases = generator of (tag, inputs, {output: (kind, want)}), limit)


def case(name, limit, alloc, args, extra=()):
    def deco(fn):
        ALL[name] = dict(limit=limit, alloc=alloc, args=args, cases=fn, extra=extra)
        return fn
    return deco


def above(got, w, kind):
    """kind 'above': a factor <= 1; values below 2^-126 (no normal float32) may be any number below 2^-126: compared from there up"""
    return (np.maximum(got, 2. ** -126).astype(f32), np.maximum(w, 2. ** -126)) if kind == "above" else (got, w)


def program(name, c, workers=6):
    fn = c.get("fn", name)
    lines = ["", "", "@H.prim_func", f"def program(d: H.Tensor, rows: int, width: int, workers={workers}):", "    H.annotate_layout({d: ROW})"]
    lines += [f'    {n} = H.alloc_vtcm({shape!r}, "{np.dtype(t).name}")' for n, shape, t, _ in c["alloc"]]
    lines.append("    H.annotate_layout({" + ", ".join(f"{n}: {l}" for n, _, _, l in c["alloc"]) + "})")
    lines.append(f"    H.work_run(@FN@, workers, {', '.join(c['args'])})")
    return "\n".join(lines) + "\n"


def run(name, text, problem=None):
    import re
    c = ALL[name]
    fn = re.findall(r"@H\.worker\ndef (\w+)\(", text)[0]
    out = dict(ok=True, calls=0, nmse={}, bad=[], limit=c["limit"])
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        try:
            f = CH.compile_source(CH.HEAD + text + program(name, c).replace("@FN@", fn), {}, t, (64,))
        except Exception as x:
            return dict(out, ok=False, bad=[f"HexTile: {type(x).__name__}: {str(x)[-400:]}"])
        q = subprocess.run(["gcc", "-O2", "-march=native", "-ffp-contract=off", "-w", "-shared", "-fPIC", f"-I{HERE}/host", f'-DGENERATED="{f}"', "-o", t / "k.so",
                            HERE / "host/run.c", "-lm"], capture_output=True, text=True)
        if q.returncode:
            return dict(out, ok=False, bad=["gcc: " + q.stderr[:600]])
        r = CH.Run(t / "k.so", CH.al(64, f32), [x[2] for x in c["alloc"]])
        names = [x[0] for x in c["alloc"]]
        worst, bad = {}, []
        for tag, inputs, wants, *rw in c["cases"]():
            rw = rw[0] if rw else (0, 0)
            if problem:                                                    # the inputs keep the premises of the block (falling=, le=)
                lang.premises(problem, lambda q: inputs[q if q in inputs else problem["params"][q]])
            for n, (_, shape, dt, _) in enumerate(c["alloc"], 1):
                r.b[n][:] = inputs[names[n - 1]].astype(dt).reshape(-1) if names[n - 1] in inputs else np.nan
            ro = [names.index(n) + 1 for n in inputs if n not in wants and n in names]
            r.call(*rw, bad, tag, ro)
            out["calls"] += 1
            for n, (kind, want, *lim) in wants.items():
                shape = c["alloc"][names.index(n)][1]
                got = r.b[names.index(n) + 1]
                got = {"row": lambda: got.reshape(shape), "tile": lambda: CH.untile(got, *shape), "ctile": lambda: CH.untile(got, *shape, "column"),
                       "exact": lambda: got.reshape(shape), "above": lambda: got.reshape(shape)}[kind]()
                w = np.asarray(want)
                got, w = above(got, w, kind)
                got = got[tuple(slice(0, q) for q in w.shape)]
                if kind == "exact":
                    if got.tobytes() != np.ascontiguousarray(w.astype(got.dtype)).tobytes():
                        bad.append(f"{tag}: {n} not exact")
                    continue
                CO.judge(worst, bad, tag, n, got, w, lim[0] if lim else c["limit"])
                if np.isinf(w).any():
                    out["inf_places"] = out.get("inf_places", 0) + int(np.isinf(w).sum())
    out.update(ok=not bad and out["calls"] > 0, nmse=worst, bad=bad[:6])
    return out


def diag_tiles(v, n):
    """n x n diagonal matrix as [tile, 32, 32] storage"""
    z = np.zeros((n // 32, 1024))
    for r_ in range(min(n, len(v))):
        z[r_ // 32, CH.DIAG[r_ % 32]] = v[r_]
    return z.reshape(n // 32, 32, 32)


# ================================================================ DSA: res = r + mask, -inf stays -inf
def dsa_cases():
    from dsa_indexer_inputs import make_variant
    for kind in CO.DSA_KINDS:
        x = make_variant(kind, 4, 256, 64, 128)
        q, k, w, m = (np.asarray(x[n], d) for n in ("q", "k", "w", "mask"))
        for t in range(4):
            r = np.asarray(w[t].reshape(1, -1) @ np.maximum(q[t] @ k.reshape(256, 128).T, 0), f16)
            z = np.zeros((32, 256), f16)
            z[0] = r
            z[1:] = 7                                                   # the other rows of the product tile are other numbers
            yield f"{kind} token {t}", dict(r=rowt(z), mask=m[t].reshape(1, -1)), dict(res=("row", r.astype(d) + m[t].astype(f16).reshape(1, -1)))


for _n in (256, 96, 32):
    def _dsa(n=_n):
        for tag, i, o in dsa_cases():
            r = CH.untile(i["r"], 32, 256)[:, :n]
            m = i["mask"][:, :n]
            m = m.copy()
            m[0, ::7] = -np.inf
            yield tag, dict(r=rowt(r), mask=m), dict(res=("row", r[:1].astype(d) + m.astype(f16)))
    ALL[f"dsa_out:{_n}"] = dict(limit=1e-6, cases=_dsa, args=["r", "mask", "res", str(_n)],
                                alloc=[("r", (32, _n), f16, RT), ("mask", (1, _n), f16, "ROW"), ("res", (1, _n), f32, "ROW")])


# ================================================================ per-row values
def _inv():
    g = np.random.default_rng(1)
    for rows in (192, 191, 65, 64, 33, 1):
        s = np.full(192, 1.0)
        s[:rows] = np.exp2(g.uniform(0, 12, rows))
        yield f"rows {rows}", dict(s=s, y=np.zeros((6, 32, 32))), dict(y=("row", diag_tiles(1 / s.astype(f32).astype(d), CH.up(rows, 32) if rows % 32 else rows))), (rows, 0)


ALL["invert_sums"] = dict(limit=5e-4, cases=_inv, args=["s", "y", "rows"], alloc=[("s", (192,), f32, "ROW"), ("y", (6, 32, 32), f16, "ROW")])


def _fac():
    g = np.random.default_rng(2)
    for rows in (32, 24, 4, 64):
        v = np.exp2(-g.uniform(0, 20, 64)).astype(f16)
        v[rows:] = 0
        yield f"rows {rows}", dict(f=v, y=np.zeros((2, 32, 32))), dict(y=("row", diag_tiles(v, 64))), (rows, 0)


ALL["fac_diag"] = dict(limit=5e-4, cases=_fac, args=["f", "y", "rows"], alloc=[("f", (64,), f16, "ROW"), ("y", (2, 32, 32), f16, "ROW")])


def gdn_chunks():
    for src, kind in G3.kinds():
        for x in G3.chunks(src, kind):
            yield f"{src} {kind} head {x['h']} chunk {x['c']}", x


def _scan():
    for tag, x in gdn_chunks():
        gv = x["g"].astype(f32).astype(d)
        c = np.cumsum(gv)
        lam = np.exp(np.clip(c, -20, 0))
        yield tag, dict(g=gv), dict(scan=("row", c), gamma=("row", c), lam=("row", lam), lamh=("row", lam))


ALL["gdn_scan"] = dict(limit=5e-3, cases=_scan, args=["g", "scan", "gamma", "lam", "lamh"],
                       alloc=[("g", (64,), f32, "ROW"), ("scan", (64,), f32, "ROW"), ("gamma", (64,), f16, "ROW"), ("lam", (64,), f32, "ROW"), ("lamh", (64,), f16, "ROW")])


def _col():
    g = np.random.default_rng(3)
    x = g.standard_normal((64, 6)).astype(f32)
    for h in range(6):
        yield f"column {h}", dict(x=x), dict(y=("exact", x[:, h])), (h, 0)


ALL["gdn_col"] = dict(limit=0, cases=_col, args=["x", "y", "rows"], alloc=[("x", (64, 6), f32, "ROW"), ("y", (64,), f32, "ROW")])


def _energy():
    g = np.random.default_rng(4)
    for s in (1.0, 30.0, 1e-3):
        x = (g.standard_normal(192) * s).astype(f32)
        e = np.cumsum(x.astype(d) ** 2)
        yield f"scale {s}", dict(x=x), dict(e=("row", e), l=("row", np.sqrt(1 + e)))


ALL["g_energy"] = dict(limit=1e-7, cases=_energy, args=["x", "e", "l"], alloc=[("x", (192,), f32, "ROW"), ("e", (192,), f32, "ROW"), ("l", (192,), f32, "ROW")])


# ================================================================ KDA diagonal block
def _kda():
    for kind in CO.KDA_KINDS:
        for x in CO.kda_chunks(kind):
            for b in (0, 32):
                sl = slice(b, b + 32)
                q, k, G, be = (np.asarray(x[n], d)[sl] for n in ("q", "k", "G", "beta"))
                E = np.exp(np.minimum(G[:, None] - G[None], 700))
                A = np.tril(np.einsum("ic,jc,ijc->ij", q, k, E))
                L = np.tril(be[:, None] * np.einsum("ic,jc,ijc->ij", k, k, E), -1)
                yield f"{kind} head {x['h']} chunk {x['c']} block {b}", dict(q=q, k=k, g=G, b=be), dict(A=("tile", A), X=("tile", np.linalg.inv(np.eye(32) + L)))


ALL["kda_diag"] = dict(limit=5e-3, cases=_kda, args=["q", "k", "g", "b", "A", "X", "work"],
                       alloc=[("q", (32, 128), f32, "ROW"), ("k", (32, 128), f32, "ROW"), ("g", (32, 128), f32, "ROW"), ("b", (32,), f32, "ROW"),
                              ("A", (32, 32), f16, RT), ("X", (32, 32), f16, RT), ("work", (32, 128), f32, "ROW")])


def _kdec():
    for kind in CO.KDA_KINDS:
        for x in CO.kda_chunks(kind):
            yield f"{kind} head {x['h']} chunk {x['c']}", dict(g=x["G"]), dict(y=("row", np.exp(np.maximum(np.asarray(x["G"], f32)[63].astype(d), -87))))


ALL["kda_dec"] = dict(limit=5e-3, cases=_kdec, args=["g", "y"], alloc=[("g", (64, 128), f32, "ROW"), ("y", (128,), f32, "ROW")])


# ================================================================ GDN: the inverse of a diagonal block, L of the block below, the decay matrix
def gdn_L(x):
    gm = x["gamma"].astype(d)
    dec = np.tril(np.exp(np.maximum(gm[:, None] - gm[None], -20))).astype(f16)
    kk = (x["k"].astype(d) @ x["k"].astype(d).T).astype(f16)
    return kk, dec


def _ginv():
    for tag, x in gdn_chunks():
        kk, dec = gdn_L(x)
        be = x["beta"].astype(f32)
        for b in (0, 32):
            sl = slice(b, b + 32)
            l = (be[sl].astype(d)[:, None] * kk[sl, sl].astype(d) * dec[sl, sl].astype(d)).astype(f16)
            l[np.triu_indices(32)] = 9.0                                       # not read
            yield f"{tag} block {b}", dict(l=rowt(l)), dict(X=("tile", np.linalg.inv(np.eye(32) + np.tril(l.astype(d), -1))))


ALL["gdn_inv"] = dict(limit=5e-3, cases=_ginv, args=["l", "X"], alloc=[("l", (32, 32), f16, RT), ("X", (32, 32), f16, RT)])


def _p2():
    """the blocks of one phase together: L of the block below the diagonal, the two inverses, the zero tile, minus the second inverse"""
    for tag, x in gdn_chunks():
        kk, dec = gdn_L(x)
        be = x["beta"].astype(f32)
        L = np.tril(be.astype(d)[:, None] * kk.astype(d) * dec.astype(d), -1)
        X = np.zeros((64, 64))
        for b in (slice(0, 32), slice(32, 64)):
            X[b, b] = np.linalg.inv(np.eye(32) + L[b, b])
        yield tag, dict(kk=rowt(kk), decay_a=dec, beta=be, inv=rowt(np.zeros((64, 64), f16))), dict(l10=("tile", L[32:64, 0:32]), inv=("tile", X), neg=("tile", -X[32:64, 32:64]))


ALL["gdn_p2"] = dict(limit=5e-3, cases=_p2, args=["kk", "decay_a", "beta", "l10", "inv", "neg"],
                     alloc=[("kk", (64, 64), f16, RT), ("decay_a", (64, 64), f16, "ROW"), ("beta", (64,), f32, "ROW"), ("l10", (32, 32), f16, RT), ("inv", (64, 64), f16, RT), ("neg", (32, 32), f16, RT)])


def _l():
    for tag, i, _ in _p2():
        kk = CH.untile(i["kk"], 64, 64)
        yield tag, dict(kk=i["kk"], d=i["decay_a"], b=i["beta"]), dict(y=("tile", kk.astype(d) * i["decay_a"].astype(d) * i["beta"].astype(d)[:, None]))


ALL["gdn_l"] = dict(limit=5e-4, cases=_l, args=["kk", "d", "b", "y"], alloc=[("kk", (64, 64), f16, RT), ("d", (64, 64), f16, "ROW"), ("b", (64,), f32, "ROW"), ("y", (64, 64), f16, RT)])


def _neg():
    g = np.random.default_rng(10)
    x = g.standard_normal((32, 32)).astype(f16)
    yield "normal", dict(x=rowt(x)), dict(y=("tile", -x.astype(d)))


ALL["neg_tile"] = dict(limit=0.0, cases=_neg, args=["x", "y"], alloc=[("x", (32, 32), f16, RT), ("y", (32, 32), f16, RT)])


def _wide():
    g = np.random.default_rng(11)
    x = np.concatenate([g.standard_normal(100), g.standard_normal(28) * 1e-7]).astype(f16)      # the last ones: float16 subnormals, exact in float32
    yield "row", dict(x=x), dict(y=("exact", x))


ALL["gdd_wide"] = dict(limit=0.0, cases=_wide, args=["x", "y"], alloc=[("x", (128,), f16, "ROW"), ("y", (128,), f32, "ROW")])


def _dec():
    for tag, x in gdn_chunks():
        s = np.cumsum(x["g"].astype(d)).astype(f32)
        yield tag, dict(s=s), dict(y=("row", np.tril(np.exp(s.astype(d)[:, None] - s.astype(d)[None]))))


ALL["g_decay"] = dict(limit=5e-3, cases=_dec, args=["s", "y"], alloc=[("s", (64,), f32, "ROW"), ("y", (64, 64), f16, "ROW")])


# ================================================================ Mamba2 M
def _m():
    from mamba2_inputs import make_inputs
    for kind in CO.SSD_KINDS:
        base, f = CO.SCALED.get(kind, (kind, 1))
        x, _ = make_inputs(128, H=8, G=1, variant=base)
        bias = x.get("dt_bias")
        bias = np.zeros(8) if bias is None else np.asarray(bias, d)
        for h in (0, 7):
            for c in range(2):
                sl = slice(c * 64, c * 64 + 64)
                dts = np.logaddexp(0.0, np.asarray(x["dt"], d)[sl, h] + bias[h]).astype(f32)
                cum = np.cumsum(dts.astype(d) * float(x["A"][h])).astype(f32)
                cb = (np.asarray(x["C"], d)[sl, 0] @ np.asarray(x["B"], d)[sl, 0].T).astype(f16).astype(f32)
                cd = cum.astype(d)
                M = np.tril(cb.astype(d) * np.exp(np.minimum(cd[:, None] - cd[None], 0))) * dts.astype(d)[None]
                yield f"{kind} head {h} chunk {c}", dict(cb=cb, c=cum, d=dts, a=np.full(32, x["A"][h])), dict(y=("tile", M))


ALL["m_lower"] = dict(limit=2e-7, cases=_m, args=["cb", "c", "d", "y"], alloc=[("cb", (64, 64), f32, "ROW"), ("c", (64,), f32, "ROW"), ("d", (64,), f32, "ROW"), ("y", (64, 64), f16, RT)])


def _mw(outs):
    def gen():
        for tag, i, o in _m():
            c, t = i["c"].astype(d), i["d"].astype(d)
            w = dict(w=("row", t * np.exp(c[63] - c)), e=("above", np.exp(c)), ee=("above", np.full(64, np.exp(c[63]))))
            yield tag, dict(c=i["c"], d=i["d"]), {k: w[k] for k in outs}
    return gen


_v = lambda *n: [(k, (64,), f32, "ROW") for k in n]
ALL["m_w"] = dict(limit=5e-3, cases=_mw(("w",)), args=["c", "c", "d", "w"], alloc=_v("c", "d", "w"))
ALL["m_ec"] = dict(limit=5e-3, cases=_mw(("e", "ee")), args=["c", "c", "e", "ee"], alloc=_v("c", "d", "e", "ee"))


# ================================================================ made-up formulas
def _band():
    g = np.random.default_rng(5)
    for s in (1.0, 1e4):
        x, w = (g.standard_normal((96, 64)) * s).astype(f32), g.standard_normal(96).astype(f32)
        i, j = np.indices((96, 64))
        yield f"scale {s}", dict(x=x, w=w), dict(y=("row", np.where(i + 3 > j, x.astype(d) * w.astype(d)[:, None], -1.5)))


ALL["g_band"] = dict(limit=1e-7, cases=_band, args=["x", "w", "y"], alloc=[("x", (96, 64), f32, "ROW"), ("w", (96,), f32, "ROW"), ("y", (96, 64), f32, "ROW")])


def _gram():
    g = np.random.default_rng(6)
    for s in (1.0, 1e3):
        a, b = (g.standard_normal((64, 64)) * s).astype(f32), g.standard_normal((64, 64)).astype(f32)
        yield f"scale {s}", dict(a=a, b=b), dict(y=("row", a.astype(d) @ b.astype(d).T))


ALL["g_gram"] = dict(limit=1e-7, cases=_gram, args=["a", "b", "y"], alloc=[("a", (64, 64), f32, "ROW"), ("b", (64, 64), f32, "ROW"), ("y", (64, 64), f32, "ROW")])


def _rbf(falling):
    def gen():
        g = np.random.default_rng(7)
        for kind in ("small", "far", "steep"):
            w, z = g.standard_normal((32, 64)), g.standard_normal((32, 64))
            u = {"small": -g.uniform(0, 1, (32, 64)), "far": -g.uniform(0, 4, (32, 64)), "steep": -g.uniform(0, 40, (32, 64))}[kind]
            u = np.cumsum(u, 0) + (0 if kind == "small" else 200.0)        # exp(u) alone leaves the float32 range
            v = g.uniform(-2, 0, (32, 64)) - (0 if kind == "small" else 200.0)
            if not falling:
                u = u[g.permutation(32)]
            w, z, u, v = (x.astype(f32) for x in (w, z, u, v))
            E = np.exp(u.astype(d)[:, None] + v.astype(d)[None])
            yield kind, dict(w=w, z=z, u=u, v=v), dict(y=("row", np.einsum("ic,jc,ijc->ij", w.astype(d), z.astype(d), E)))
    return gen


for _n, _f in (("g_rbf", False), ("g_rbf_falling", True)):
    ALL[_n] = dict(limit=1e-7, cases=_rbf(_f), args=["w", "u", "z", "v", "y"],
                   alloc=[(n, (32, 64), f32, "ROW") for n in ("w", "u", "z", "v")] + [("y", (32, 32), f32, "ROW")])


def _L(g, n, s):
    return np.tril(g.standard_normal((n, n)) * s, -1).astype(f32)


def _gsolve():
    g = np.random.default_rng(8)
    for s in (0.03, 0.2):
        L, B = _L(g, 64, s), g.standard_normal((64, 32)).astype(f32)
        yield f"scale {s}", dict(L=L + np.triu(np.full((64, 64), 9.0)), B=B), dict(x=("row", np.linalg.solve(np.eye(64) + L.astype(d), B.astype(d))))


ALL["g_solve"] = dict(limit=1e-7, cases=_gsolve, args=["L", "B", "x"], alloc=[("L", (64, 64), f32, "ROW"), ("B", (64, 32), f32, "ROW"), ("x", (64, 32), f32, "ROW")])


def _ginv64():
    g = np.random.default_rng(9)
    for s in (0.03, 0.2):
        L = _L(g, 64, s)
        yield f"scale {s}", dict(L=L + np.triu(np.full((64, 64), 9.0))), dict(x=("row", np.linalg.inv(np.eye(64) + L.astype(d))))


def _ginv16():
    """float16 tiles: the exact inverse of a computed L (R49 row pairs), two tiles wide"""
    g = np.random.default_rng(19)
    for s in (0.02, 0.1):
        a, w = (g.standard_normal((64, 64)) * s).astype(f32), g.uniform(0.2, 1.5, 64).astype(f32)
        yield f"scale {s}", dict(a=a, w=w), dict(z=("tile", np.linalg.inv(np.eye(64) + np.tril(a.astype(d) * w.astype(d)[:, None], -1))))


ALL["g_inv16"] = dict(limit=1e-5, cases=_ginv16, args=["a", "w", "z"],
                      alloc=[("a", (64, 64), f32, "ROW"), ("w", (64,), f32, "ROW"), ("z", (64, 64), f16, RT)])


def _blend():
    """y = x s + 2 q in float32, stored in float16, (y - x) / 2 in tiles (R50); q w, w one number per row, in tiles (pair order)"""
    g = np.random.default_rng(20)
    for s in (1.0, 200.0):
        x, u = (g.standard_normal((32, 64)) * s).astype(f32), (g.standard_normal((32, 64)) * s).astype(f16)
        p, w = g.uniform(-2, 2, 32).astype(f32), g.uniform(-1, 1, 32).astype(f32)
        y = x.astype(d) * p.astype(d)[:, None] + 2 * u.astype(d)
        yield f"scale {s}", dict(x=x, q=rowt(u), s=p, w=w), dict(h=("row", y), m=("tile", (y - x.astype(d)) * 0.5))


ALL["g_blend"] = dict(limit=1e-6, cases=_blend, args=["x", "q", "s", "h", "m"],
                      alloc=[("x", (32, 64), f32, "ROW"), ("q", (32, 64), f16, RT), ("s", (32,), f32, "ROW"), ("h", (32, 64), f16, "ROW"),
                             ("m", (32, 64), f16, RT)])


def _rowscale():
    for tag, i, _ in _blend():
        u = CH.untile(i["q"], 32, 64)
        yield tag, dict(q=i["q"], w=i["w"]), dict(z=("tile", u.astype(d) * i["w"].astype(d)[:, None] + u.astype(d)))


ALL["g_rowscale"] = dict(limit=1e-5, cases=_rowscale, args=["q", "w", "z"], alloc=[("q", (32, 64), f16, RT), ("w", (32,), f32, "ROW"), ("z", (32, 64), f16, RT)])

ALL["g_inv"] = dict(limit=1e-7, cases=_ginv64, args=["L", "x"], alloc=[("L", (64, 64), f32, "ROW"), ("x", (64, 64), f32, "ROW")])


def _over(n, m, zero=False):
    """float16 pairs: products and differences on both sides of 65504, sums that stay finite"""
    g = np.random.default_rng(47)
    for big in (1.0, 400.0, 3e4):
        a = (g.standard_normal((n, m)) * big).clip(-6e4, 6e4).astype(f16)
        b = (g.standard_normal((n, m)) * big).clip(-6e4, 6e4).astype(f16)
        if big > 1:                                                    # large products in pairs that cancel up to a remainder
            a[:, m // 2:], b[:, m // 2:] = a[:, :m // 2], (-b[:, :m // 2].astype(d) * 0.75).astype(f16)
        yield f"scale {big}", a, b


def _r47(f):
    def cases():
        for name, a, b in _over(64, 128):
            yield (name, *f(a, b, a.astype(d), b.astype(d)))
    return cases


_AB = [("a", (64, 128), f16, "ROW"), ("b", (64, 128), f16, "ROW")]
_S16 = lambda x: x[:, 0].copy()
for _n, _f, _args, _alloc in (
        ("g_dot16", lambda a, b, A, B: (dict(a=a, b=b), dict(y=("row", (A * B).sum(1)))), ["a", "b", "y"], [*_AB, ("y", (64,), f32, "ROW")]),
        ("g_diff16", lambda a, b, A, B: (dict(a=a, b=b), dict(y=("row", (A - B).sum(1)))), ["a", "b", "y"], [*_AB, ("y", (64,), f32, "ROW")]),
        ("g_prod32", lambda a, b, A, B: (dict(a=a, b=b), dict(y=("row", A * B))), ["a", "b", "y"], [*_AB, ("y", (64, 128), f32, "ROW")]),
        ("g_colsum", lambda a, b, A, B: (dict(a=a, b=b), dict(y=("row", (A * B).sum(0)))), ["a", "b", "y"], [*_AB, ("y", (128,), f32, "ROW")]),
        ("g_half16", lambda a, b, A, B: (dict(a=a), dict(y=("row", (0.5 * A).sum(1)))), ["a", "y"], [_AB[0], ("y", (64,), f32, "ROW")]),
        ("g_scale16", lambda a, b, A, B: (dict(x=a.astype(f32), s=_S16(a), t=_S16(b)), dict(y=("row", A + (A * B)[:, :1]))), ["x", "s", "t", "y"],
         [("x", (64, 128), f32, "ROW"), ("s", (64,), f16, "ROW"), ("t", (64,), f16, "ROW"), ("y", (64, 128), f32, "ROW")]),
        ("g_vec16", lambda a, b, A, B: (dict(s=_S16(a), t=_S16(b)), dict(y=("row", (A * B)[:, 0]))), ["s", "t", "y"],
         [("s", (64,), f16, "ROW"), ("t", (64,), f16, "ROW"), ("y", (64,), f32, "ROW")])):
    ALL[_n] = dict(limit=1e-7, cases=_r47(_f), args=_args, alloc=_alloc)


def _pack(width, two=False, by=1):
    def gen():
        g = np.random.default_rng(12)
        for kind in ("normal", "large", "inf"):
            a = (g.standard_normal((40 // by, width)) * (3e4 if kind == "large" else 1)).clip(-65504, 65504).astype(f16)
            if kind == "inf":
                a[3, ::7] = np.inf
            b, want = g.standard_normal((40, width)).astype(f32), np.zeros((64, width))
            want[:40] = np.repeat(a, by, 0)
            yield kind, dict(a=a, **(dict(b=b) if two else {})), dict(y=("tile", want), **(dict(z=("row", 2.0 * b.astype(d) + 1.0)) if two else {}))
    return gen


for _n, _w, _two, _by in (("g_pack96", 96, False, 1), ("g_pack_two", 96, True, 1), ("g_pack32", 32, False, 1), ("g_pack32_by4", 32, False, 4)):
    ALL[_n] = dict(limit=1e-7, cases=_pack(_w, _two, _by), args=["a", *["b"] * _two, "y", *["z"] * _two, "40"],
                   alloc=[("a", (40 // _by, _w), f16, "ROW"), *[("b", (40, _w), f32, "ROW")] * _two, ("y", (64, _w), f16, RT), *[("z", (40, _w), f32, "ROW")] * _two])


def _dsa_pack(h, dim=None):
    def gen():
        g = np.random.default_rng(13)
        for kind in ("normal", "large"):
            x = (g.standard_normal((h, dim) if dim else (h,)) * (3e4 if kind == "large" else 1)).clip(-65504, 65504).astype(f16)
            yield kind, dict(x=x), dict(y=("tile", x.astype(d) if dim else x[None].astype(d)))          # dsa_w: only row 0 is defined
    return gen


for _h, _d in ((32, 64), (64, 128), (96, 192)):
    ALL[f"pack_q:{_h}"] = dict(limit=0, cases=_dsa_pack(_h, _d), args=["x", "y", str(_h), str(_d)], alloc=[("x", (_h, _d), f16, "ROW"), ("y", (_h, _d), f16, RT)])
    ALL[f"dsa_w:{_h}"] = dict(limit=0, cases=_dsa_pack(_h), args=["x", "y", str(_h)], alloc=[("x", (_h,), f16, "ROW"), ("y", (32, _h), f16, RT)])


def _one_exp(n):
    def gen():
        g = np.random.default_rng(14)
        for v in (0.0, -1.0, 1.5, -12.0, -87.0, 80.0, *g.uniform(-20, 5, 6)):
            x = np.full((64,), np.nan, f16)                                    # only the row that is read holds a number
            x[n] = v
            yield f"exp {v:.2f}", dict(g=x), dict(a=("row", np.full((64,), np.exp(x[n].astype(d)))))
    return gen


ALL["gdd_decay"] = dict(limit=1e-10, cases=_one_exp(0), args=["g", "a"], alloc=[("g", (64,), f16, "ROW"), ("a", (64,), f32, "ROW")])
ALL["g_one"] = dict(limit=1e-10, cases=_one_exp(5), args=["g", "a"], alloc=[("g", (64,), f16, "ROW"), ("a", (64,), f32, "ROW")])


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], Path(sys.argv[2]).read_text(), json.loads(sys.argv[3]) if sys.argv[3:] else None), indent=1))
