"""Host check of variants (gcc, no simulator, no phone).   check_host.py <problem> <out json> <sources.json> [--only a,b]   also runs the code of the library entry ("library")
sources.json: {problem: {variant name: source}} of the derived space (tileweave/tw_derive space.py); per-variant runs with a time limit: tw_derive/hostcheck.py.
Reference: float64, from the float16 inputs.  Every output of every call: NMSE <= 5e-4, finite, padding right, nothing written elsewhere, no two threads on one place, inputs unchanged."""
import ctypes
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TL = Path(os.environ.get("TILELANG_ROOT", ROOT / "tilelang"))                       # TileLang with the Hexagon extension (HexTile); default: next to this repository
LIB = Path(os.environ.get("TW_LIBRARY", HERE.parent / "tw_llm/library/entries"))   # earlier block library, comparison only
os.environ["TVM_LIBRARY_PATH"] = f"{TL}/build/lib"
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE), str(TL), f"{TL}/3rdparty/tvm/python"]
import gen  # noqa: E402
from problems import P  # noqa: E402
from programs import HEAD, TEST  # noqa: E402

LIMIT, TINY, f16, f32 = 5e-4, 2. ** -14, np.float16, np.float32
up = lambda a, m: -(-a // m) * m
DIAG = [r // 2 * 64 + 2 * r + r % 2 for r in range(32)]


def library(block):
    """code.py of the library entry of a block, as it is"""
    d, = [f.parent for f in LIB.glob("*/*/spec.json") if json.loads(f.read_text())["block"] == block]
    return (d / "code.py").read_text()


def compile_source(text, params, out, tensor):
    """HexTile -> C in this process"""
    f = out / "kernel.py"
    f.write_text(text)
    spec = importlib.util.spec_from_file_location(f"k{abs(hash(str(out)))}", f)
    m = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.program.compile(output_dir=out / "gen", tensor_specs={"d": dict(shape=list(tensor), dtype="float32")}, **params)
    return out / "gen/generated.c"


def tiles(a, order="row"):
    r, c = a.shape
    x = a.reshape(r // 32, 32, c // 32, 32).transpose(0, 2, 1, 3).reshape(r // 32, c // 32, 16, 2, 32).swapaxes(3, 4)
    return (x if order == "row" else x.swapaxes(0, 1)).reshape(-1)


def untile(v, r, c, order="row"):
    x = v.reshape((r // 32, c // 32, 16, 32, 2) if order == "row" else (c // 32, r // 32, 16, 32, 2))
    x = x if order == "row" else x.swapaxes(0, 1)
    return x.swapaxes(3, 4).reshape(r // 32, c // 32, 32, 32).transpose(0, 2, 1, 3).reshape(r, c)


def nmse(got, want):
    g, w = got.astype(np.float64), want.astype(np.float64)
    s = (w ** 2).sum()
    return float(((g - w) ** 2).sum() / s) if s else float((g ** 2).sum())


class Run:
    """buffers of one compiled program as numpy arrays; call() = one dispatch"""
    def __init__(s, so, data, types):
        s.l, s.data = ctypes.CDLL(str(so)), data
        s.l.address_of.restype, s.l.size_of.restype = ctypes.c_void_p, ctypes.c_size_t
        s.l.run.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        assert s.go(1, 1, 1) == 0
        assert s.l.buffers() == len(types) + 1, "buffers"
        s.b = [data] + [np.frombuffer((ctypes.c_char * s.l.size_of(i + 1)).from_address(s.l.address_of(i + 1)), t) for i, t in enumerate(types)]

    def go(s, a, b, dry=0): return s.l.run(s.data.ctypes.data, s.data.nbytes, a, b, dry)

    def call(s, a, b, bad, what, read_only):
        old = [x.copy() for x in s.b]
        rc = s.go(a, b)
        if rc:
            bad.append(f"{what}: status {rc}")
        if s.l.conflicts_():
            bad.append(f"{what}: {s.l.conflicts_()} half words written by two threads, buffer {s.l.clash()}")
        if s.l.guards():
            bad.append(f"{what}: written outside buffer {s.l.guards() - 1}")
        bad += [f"{what}: input buffer {i} changed" for i in read_only if old[i].tobytes() != s.b[i].tobytes()]
        return old


def value(worst, bad, what, name, got, want):
    if not np.isfinite(got).all():
        bad.append(f"{what}: {name} not finite")
        return
    n = nmse(got, want)
    if np.abs(want).max(initial=0) < TINY:                        # nothing but values that float16 arithmetic flushes to 0: absolute error
        n = 0. if np.abs(got.astype(np.float64) - want).max() < TINY else np.inf
    worst[name] = max(worst.get(name, 0.), n)
    if n > LIMIT:
        bad.append(f"{what}: {name} NMSE {n:.1e}")


# ---- online softmax, with and without a mask
def online(so, c, masked):
    g, (top, BC, gqa) = np.random.default_rng(20261220), (c["top"], c["BC"], c["gqa"])
    r = Run(so, al(64, f32), [f16, f16, f16, f32, f32, f16, f16])
    _, scores, probs, resc, maxima, sums, scratch, mask = r.b
    worst, bad, calls = {}, [], 0
    steps = [BC, BC, min(BC, 69), BC, max(1, BC - 33), 64, 1, BC - 1]
    for rows in dict.fromkeys([*([top // gqa * gqa, (top - 32) // gqa * gqa] if masked else [top, top - 32]), up(70, gqa) if masked else 83, up(33, gqa) if masked else 33, gqa if masked else 1]):
        for kind in ("causal", "zero", "finite", "spikes", "closed rows", "closed step", "lowest") if masked else ("plain", "spikes"):
            m, l = np.full(rows, -1e4), np.zeros(rows)
            maxima[:], sums[:] = -1e4, 0
            probs[:], scratch[:] = np.nan, np.nan                     # rows behind the valid ones: finite up to the next multiple of 32 (R11), the rest untouched
            resc[:] = 0                                               # off-diagonal places: 0, set by the caller; the diagonal: unknown
            resc.reshape(top // 32, 1024)[:, DIAG] = np.nan
            start, total = 0, sum(steps)
            for k, kv in enumerate(steps):
                x = (g.standard_normal((top, BC)) * (12 if kind == "spikes" else 2)).astype(f16)
                x[:, kv:] = 60
                T, J = np.arange(top // gqa)[:, None], start + np.arange(BC)[None]
                z = np.zeros((top // gqa, BC))
                if kind == "causal":
                    z = np.where(J <= 5 + T * (total / (top // gqa)), 0, -np.inf)
                elif kind == "finite":
                    z = -15.99 * g.random(z.shape)
                elif kind == "spikes":
                    z = np.where(g.random(z.shape) < .5, 0, -np.inf)
                    z[:, 0] = 0
                elif kind == "closed rows":
                    z = np.where(T % 3 == 1, -np.inf, 0) + z
                elif kind == "closed step":
                    z[:] = -np.inf if k % 2 else 0
                elif kind == "lowest":
                    z = np.where(g.random(z.shape) < .3, g.choice([-65504., -16., -17.], z.shape), 0)
                    z[:, 0] = 0
                full = np.full((top // gqa, BC + 64), np.nan)
                full[:rows // gqa if masked else 0, 64:64 + kv] = (z[:, :kv])[:rows // gqa if masked else 0]
                mask[:], scores[:] = full.astype(f16).reshape(-1), tiles(x)
                what = f"{kind} rows {rows} of {top} step {k} columns {kv} of {BC} gqa {gqa}"
                r.call(rows, kv, bad, what, (1, 7))
                calls += 1
                s = x[:rows, :kv].astype(np.float64)
                if masked:
                    q = np.repeat(full[:rows // gqa, 64:64 + kv].astype(f16).astype(np.float64), gqa, 0)
                    s = np.where(q > -16, s + np.where(q > -16, q, 0) * gen.Eqs(P["softmax"]).p["consts"]["log2e"], -np.inf)
                n = np.maximum(m, s.max(1))
                p, f = np.exp2(s - n[:, None]), np.exp2(m - n)
                m, l = n, l * f + p.sum(1)
                y, d = untile(probs, top, BC), resc.reshape(top // 32, 1024)
                value(worst, bad, what, "probs", y[:rows, :kv], p)
                value(worst, bad, what, "maxima", maxima[:rows], m)
                value(worst, bad, what, "sums", sums[:rows], l)
                value(worst, bad, what, "rescale", d[:, DIAG].reshape(-1)[:rows], f)
                pr = np.abs(y[:rows, :kv].astype(np.float64).sum(1) - p.sum(1)).max()
                off = d.copy()
                off[:, DIAG] = 0
                if y[:rows, kv:].any() or off.any():
                    bad.append(f"{what}: padding not 0")
                if not all(np.isfinite(v).all() for v in (y[:up(rows, 32)], maxima[:up(rows, 64)], sums[:up(rows, 64)], d[:up(rows, 32) // 32])):
                    bad.append(f"{what}: padded rows not finite up to the multiple of 32")
                start += kv
    return worst, bad, calls


def al(shape, t):
    n = int(np.prod(shape)) * np.dtype(t).itemsize + 8192
    r = np.empty(n + 256, np.uint8)
    o = -r.ctypes.data % 128 + 4096                                  # room for the guards of buffer 0
    al.keep = r
    return r[o:o + n - 8192].view(t).reshape(shape)


def layout_q(so, c):
    g, BR, G, top = np.random.default_rng(1), c["BR"], c["gqa"], up(c["BR"] * c["gqa"], 32)
    r, worst, bad, n = Run(so, al(64, f32), [f16, f16]), {}, [], 0
    for q in (BR, BR - 1, 17, 1):
        x = g.standard_normal((G, BR, 128)).astype(f16)
        x[:, q:] = np.nan
        r.b[1][:], r.b[2][:] = x.reshape(-1), np.nan
        r.call(q, 0, bad, f"q_rows {q}", (1,))
        y, n = untile(r.b[2], top, 128), n + 1
        value(worst, bad, f"q_rows {q} of {BR} gqa {G}", "y", y[:q * G], x[:, :q].transpose(1, 0, 2).reshape(-1, 128))
        if not np.isfinite(y[:up(q * G, 32)]).all():
            bad.append(f"q_rows {q}: padded rows not finite up to the multiple of 32")
    return worst, bad, n


def layout_v(so, c):
    g, top = np.random.default_rng(1), c["top"]
    r, worst, bad, n = Run(so, al(64, f32), [f16, f16]), {}, [], 0
    for q in (n for n in (top, top - 1, top - 32, 97, 64, 33, 2, 1) if n <= top):
        x = g.standard_normal((top, 128)).astype(f16)
        x[q:] = np.nan
        r.b[1][:], r.b[2][:] = x.reshape(-1), 7
        r.call(q, 0, bad, f"kv_rows {q}", (1,))
        y, n = untile(r.b[2], top, 128, "column"), n + 1
        value(worst, bad, f"kv_rows {q} of {top}", "y", y[:q], x[:q])
        if y[q:up(q, 32)].any() or np.isnan(y[q:up(q, 32)]).any():
            bad.append(f"kv_rows {q}: padding not 0")
    return worst, bad, n


def convert_out(so, c):
    g, BR, G, top = np.random.default_rng(1), c["BR"], c["gqa"], up(c["BR"] * c["gqa"], 32)
    r, worst, bad, n = Run(so, al(64, f32), [f16, f32]), {}, [], 0
    for q in (BR, BR - 1, 17, 1):
        x = g.standard_normal((top, 128)).astype(f16)
        x[q * G:] = np.nan
        r.b[1][:], r.b[2][:] = tiles(x), 7
        r.call(q, 0, bad, f"tokens {q}", (1,))
        y, n = r.b[2].reshape(G, BR, 128), n + 1
        value(worst, bad, f"tokens {q} of {BR} gqa {G}", "y", y[:, :q], x[:q * G].reshape(q, G, 128).transpose(1, 0, 2))
        if (y[:, q:] != 7).any():
            bad.append(f"tokens {q}: rows behind the end written")
    return worst, bad, n


def norm_out(so, c):
    g, top, cols = np.random.default_rng(1), c["top"], c["cols"]
    d = al((200, c["N"]), f32)
    r, worst, bad, n = Run(so, d, [f16, f32]), {}, [], 0
    for q, first in ((top, 0), (top - 1, 7), (33, 96), (2, 1), (1, 199)):
        x = (g.standard_normal((top, cols)) * 4).astype(f16)
        x[q:] = np.nan
        s = np.exp2(g.uniform(0, 12, up(top, 64))).astype(f32)
        s[q:] = 0
        r.b[1][:], r.b[2][:], d[:] = tiles(x), s, -7.25
        r.call(q, first, bad, f"rows {q} first {first}", (1, 2))
        want, w = x[:q].astype(np.float64) / s[:q, None].astype(np.float64), np.ones(d.shape, bool)
        w[first:first + q, :cols] = False
        value(worst, bad, f"rows {q} first {first} cols {cols}", "y", d[first:first + q, :cols] * s[:q, None], want * s[:q, None])
        n += 1
        if (d[w] != -7.25).any():
            bad.append(f"rows {q}: written outside the part")
    return worst, bad, n


def gdn_gate(so, c):
    g, top = np.random.default_rng(3), c["top"]
    r, worst, bad, n = Run(so, al(64, f32), [f32, f16, f32, f16]), {}, [], 0
    for q in (n for n in (top, top - 1, 33, 32, 1) if n <= top):
        v, k, b = (g.standard_normal((top, 128)) * 4).astype(f32), g.standard_normal((top, 128)).astype(f16), g.uniform(0, 1, up(top, 64)).astype(f32)
        v[q:], b[q:] = np.nan, np.nan                                 # rows behind the valid ones: only the tile input is finite there (HMX output)
        r.b[1][:], r.b[2][:], r.b[3][:], r.b[4][:] = v.reshape(-1), tiles(k), b, np.nan
        r.call(q, 0, bad, f"rows {q}", (1, 2, 3))
        y, n = untile(r.b[4], top, 128, "column"), n + 1
        value(worst, bad, f"rows {q} of {top}", "y", y[:q], b[:q, None].astype(np.float64) * (v[:q].astype(np.float64) - k[:q]))
        if not np.isfinite(y[:up(q, 32)]).all():
            bad.append(f"rows {q}: padded rows not finite up to the multiple of 32")
    return worst, bad, n


def gdn_decay(so, c):
    g, top = np.random.default_rng(4), c["top"]
    r, worst, bad, n = Run(so, al(64, f32), [f16, f16, f16]), {}, [], 0
    for q in (n for n in (top, top - 1, 33, 32, 1) if n <= top):
        x, d = g.standard_normal((top, 64)).astype(f16), np.tril(np.exp2(-g.uniform(0, 20, (top, 64)))).astype(f16)
        d[q:] = np.nan
        r.b[1][:], r.b[2][:], r.b[3][:] = tiles(x), d.reshape(-1), np.nan
        r.call(q, 0, bad, f"rows {q}", (1, 2))
        y, n = untile(r.b[3], top, 64), n + 1
        value(worst, bad, f"rows {q} of {top}", "y", y[:q], x[:q].astype(np.float64) * d[:q])
        if not np.isfinite(y[:up(q, 32)]).all():
            bad.append(f"rows {q}: padded rows not finite up to the multiple of 32")
    return worst, bad, n


CASES = {"softmax": [dict(top=352, BC=320, gqa=4), dict(top=160, BC=192, gqa=2), dict(top=128, BC=640, gqa=8), dict(top=96, BC=64, gqa=6), dict(top=352, BC=320, gqa=4, absent=1), dict(top=96, BC=64, gqa=6, absent=1)],
         "softmax_nomask": [dict(top=352, BC=320, gqa=4), dict(top=96, BC=64, gqa=4)],
         "layout_q": [dict(BR=48, gqa=4), dict(BR=40, gqa=2), dict(BR=32, gqa=6)], "convert_out": [dict(BR=48, gqa=4), dict(BR=40, gqa=2), dict(BR=32, gqa=6)], "layout_v": [dict(top=192), dict(top=64)],
         "norm_out": [dict(top=96, cols=128, N=128), dict(top=64, cols=96, N=160), dict(top=64, cols=32, N=32)],
         "gdn_gate": [dict(top=64), dict(top=128)], "gdn_decay": [dict(top=64), dict(top=128)]}
RUN = {"softmax": lambda so, c: online(so, c, not c.get("absent")), "softmax_nomask": lambda so, c: online(so, c, False), "layout_q": layout_q, "layout_v": layout_v, "convert_out": convert_out, "norm_out": norm_out, "gdn_gate": gdn_gate, "gdn_decay": gdn_decay}


def one(job):
    problem, n, text, k = job
    c = CASES[problem][k]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        try:
            f = compile_source(HEAD + text + TEST[problem + ("_absent" if c.get("absent") else "")], {a: b for a, b in c.items() if a not in ("N", "absent")}, d, (200, c["N"]) if "N" in c else (64,))
        except Exception as x:
            return n, k, {}, [f"HexTile: {type(x).__name__}: {str(x)[-300:]}"], 0
        q = subprocess.run(["gcc", "-O2", "-march=native", "-ffp-contract=off", "-w", "-shared", "-fPIC", f"-I{HERE}/host", f'-DGENERATED="{f}"', "-o", d / "k.so", HERE / "host/run.c", "-lm"], capture_output=True, text=True)
        if q.returncode:
            return n, k, {}, ["gcc: " + q.stderr[:600]], 0
        w, bad, calls = RUN[problem](d / "k.so", c)
        return n, k, w, bad, calls


def main(problem, out, sources, only=None):
    src = dict(json.loads(Path(sources).read_text())[problem])
    try:
        src["library"] = library(problem)
    except ValueError:                                                # no library entry: the existing hand-written version of the operator kernel
        from existing import EXISTING
        src["library"] = EXISTING[problem]
    if only:
        src = {n: t for n, t in src.items() if n in only}
    jobs = [(problem, n, t, k) for n, t in src.items() for k in range(len(CASES[problem]))]
    res = {n: dict(ok=True, calls=0, nmse={}, bad=[]) for n in src}
    with ProcessPoolExecutor(int(os.environ.get("TW_JOBS", 40))) as ex:
        for n, k, w, bad, calls in ex.map(one, jobs, chunksize=1):
            r = res[n]
            r["calls"] += calls
            r["bad"] += [f"{CASES[problem][k]}: {b}" for b in bad[:3]]
            r["ok"] &= not bad
            r["nmse"] = {x: max(w.get(x, 0), r["nmse"].get(x, 0)) for x in {*w, *r["nmse"]}}
    Path(out).write_text(json.dumps(dict(problem=problem, cases=CASES[problem], limit=LIMIT, variants=res), indent=1) + "\n")
    bad = {n: r["bad"][:2] for n, r in res.items() if not r["ok"]}
    print(problem, "variants", len(res) - 1, "passed", sum(r["ok"] for n, r in res.items() if n != "library"), "library", res.get("library", {}).get("ok"), res.get("library", {}).get("nmse"))
    for x in sorted({x for r in res.values() for x in r["nmse"]}):
        v = [r["nmse"].get(x, 0) for n, r in res.items() if n != "library"]
        print(f"  {x}: NMSE of the variants {min(v):.1e} .. {max(v):.1e}")
    for n, b in list(bad.items())[:6]:
        print("  BAD", n, *b, sep="\n      ")
    return not bad


if __name__ == "__main__":
    a = sys.argv[4:]
    opt = dict(zip(a[::2], a[1::2]))
    sys.exit(not main(sys.argv[1], sys.argv[2], sys.argv[3], opt.get("--only", "").split(",") if "--only" in opt else None))
