"""One small program per (call of a block, variant): the call alone, repeated.  The same C runs on the host (gcc, right or wrong) and on the phone (right or wrong, and time).
Everything in it follows from the call (calls.py) and from the formats of the @block; no operator is known here.

    choose({shape: {Call: n}}, problem)      a few calls that stand for all of them, and what share of the time of every shape each stands for
    program(call, source, variant)           HexTile text: the buffers of the call, one set per thread when every thread makes its own calls, and `reps` calls
    compile_c(text, out, off)                HexTile -> C
    Host(c file, block, workdir).check(loads, limit)   -> ([what is wrong], {input kind and output: NMSE})"""
import ctypes
import importlib.util
import json
import math
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TL = Path(os.environ.get("TILELANG_ROOT", ROOT.parent / "tilelang"))
SIZE = {"float16": 2, "float32": 4, "int32": 4}
MOST = 3                                                                      # calls per block that are measured
WORKERS, STACK = 6, 65536


# ---- which calls stand for the others
def base(call, beside=()):
    """a call without what does not change its work: the first row of a transfer, the rows of the tensor it is taken from, the number of the other threads,
    which column is taken (beside: positions of such arguments)"""
    args = [("num", 0) if k in beside else a for k, a in enumerate(call.args)]
    if call.fn.endswith("_stream"):
        rows = args[4][1]
        args[0], args[3] = ("buf", (rows, *args[0][1][1:]), *args[0][2:]), ("num", 0)
    return call._replace(args=tuple(args), workers=WORKERS if call.how != "main" else 1)


def choose(per_shape, size, beside=lambda c: ()):
    """per_shape: {shape: {Call: n}};  size: Call -> work of one call.  -> ([calls], {shape: [weight per call]}): every call counts for the measured one nearest in size,
    in units of that one's work"""
    total, share = {}, {}
    for shape, cs in per_shape.items():
        for c, n in cs.items():
            b = base(c, beside(c))
            total.setdefault(shape, {}).setdefault(b, 0)
            total[shape][b] += n
        s = sum(n * size(c) for c, n in total[shape].items())
        for c, n in total[shape].items():
            share[c] = share.get(c, 0) + n * size(c) / s
    order = sorted(share, key=lambda c: (-share[c], repr(c)))
    pick, left = [], sum(share.values())
    for c in order:                                                           # the heaviest, but not two of nearly the same size
        if len(pick) < MOST and not any(p.fn == c.fn and p.how == c.how and same_kind(p, c) and abs(math.log(size(c) / size(p))) < .3 for p in pick) and share[c] > .02 * left:
            pick.append(c)
    far = lambda a, b: (a.fn != b.fn or a.how != b.how, sum(abs(math.log(max(x, 1) / max(y, 1))) for x, y in zip(sizes(a), sizes(b))), repr(b))
    out = {}
    for shape, cs in total.items():
        w = [0.0] * len(pick)
        for c, n in cs.items():
            k = min(range(len(pick)), key=lambda k: far(c, pick[k]))
            w[k] += n * size(c) / size(pick[k])
        out[shape] = w
    return pick, out


def short(call, given, axis):
    """the same call with fewer columns than its buffers have, where the block allows that: the shortest one and one between.  For right or wrong only: they stand for no time.
    given: names of the arguments in order; axis: (valid length, full length, what the valid one is a multiple of)"""
    n, full, step = axis
    if not full or n not in given or call.args[k := given.index(n)][0] != "num":
        return []
    now = call.args[k][1]
    return [call._replace(args=(*call.args[:k], ("num", m), *call.args[k + 1:])) for m in sorted({step, -(-(now * 3 // 8) // step) * step}) if m < now]


def sizes(c): return [d for a in c.args if a[0] == "buf" for d in a[1]] + [a[1] for a in c.args if a[0] == "num"]
def same_kind(a, b):
    """nearly the same proportions: no buffer dimension differs by more than 30 %"""
    x, y = sizes(a), sizes(b)
    return len(x) == len(y) and all(abs(math.log(max(p, 1) / max(q, 1))) < .3 for p, q in zip(x, y))


# ---- the program
def layout(expr, shape):
    """the layout of the kernel's buffer for a part of that shape"""
    if "physical_tile32" not in expr:
        return expr
    r, c = shape[-2:]
    order = "column" if "tile_order='column'" in expr else "row"
    a, b = (c * 64, 2048) if order == "row" else (2048, r * 64)
    return f"H.layout.physical_tile32(zip=2, tile_order={order!r}, byte_row_stride={a}, byte_column_stride={b}, slot_plane_stride={r * c * 2}, slot_bytes={r * c * 2}, padded_rows={r})"


def ring_rows(call, variant):
    """a block that fetches its own rows does it in groups as large as the variant's bundle: the ring has that many rows"""
    return int(re.match(r"[a-z]*[A-Z]+b(\d+)", variant)[1]) if call.fn.endswith("_stream") else None


def buffers(call, variant):
    """[(name, shape, dtype, layout expression, memory, lanes)] in the order of the arguments"""
    out, R = [], ring_rows(call, variant)
    for k, a in enumerate(call.args):
        if a[0] == "buf":
            shape = a[1] if not (R and k == 1) else (WORKERS, a[1][1], R, a[1][3])
            out.append((f"pick_b{k}", shape, a[2], layout(a[3], shape), a[4], WORKERS if call.how == "own" else 1))
    return out


def program(call, source, variant):
    bs, names, args = buffers(call, variant), {}, []
    for n, *_ in bs:
        names[int(n[6:])] = n
    for k, a in enumerate(call.args):
        args.append(f"{names[k]}[tid]" if a[0] == "buf" and call.how == "own" else names[k] if a[0] == "buf" else "None" if a[0] == "none" else repr(a[1]) if a[0] == "num" else None)
    for k, a in enumerate(call.args):                                         # a layout parameter belongs to the tile buffer in front of it
        if a[0] == "layout":
            args[k] = next(b[3] for b in bs if b[3] != "ROW" and call.args[int(b[0][6:])][3] == a[1])
    lay = {}
    for n, _, _, l, *_ in bs:
        lay.setdefault(l, f"L{len(lay)}" if l != "ROW" else "ROW")
    args = [lay.get(x, x) if isinstance(x, str) else x for x in args]
    text = "from __future__ import annotations\n\nfrom tilelang.hexagon import language as H\n\nROW = H.layout.row_major()\n" + "".join(f"{v} = {k}\n" for k, v in lay.items() if v != "ROW") + "\n\n" + source.strip("\n") + "\n\n\n"
    ns = ", ".join(n for n, *_ in bs)
    a = ", ".join(args)
    head = "" if call.fn.endswith("_span") else "tid, nworkers, " if call.how == "split" else "0, 1, "
    if call.how in ("own", "split"):
        text += (f"@H.worker\ndef pick_caller(tid, nworkers, {ns}, reps):\n    H.stack_budget({STACK})\n    for r_ in H.serial(H.scalar_cast(reps, \"int32\")):\n        {call.fn}({head}{a})\n\n\n")
        body = f"    H.work_run(pick_caller, workers, {ns}, reps)\n"
    elif call.how == "team":
        body = f"    for r_ in H.serial(reps):\n        H.work_run({call.fn}, workers, {a})\n"
    else:
        body = f"    for r_ in H.serial(reps):\n        {call.fn}({head}{a})\n"
    text += "@H.prim_func\ndef program(d: H.Tensor, reps: int, width: int, workers=6):\n    H.annotate_layout({d: ROW})\n"
    for n, shape, dt, _, mem, lanes in bs:
        text += f"    {n} = H.alloc_{'vtcm' if mem == 'vtcm' else 'ddr'}({(lanes, *shape) if call.how == 'own' else tuple(shape)!r}, \"{dt}\")\n"
    text += "    H.annotate_layout({" + ", ".join(f"{n}: {lay[l]}" for n, _, _, l, *_ in bs) + "})\n"
    return text + body + "    H.drain()\n"


def hextile():
    """import HexTile (slow: once per process, before the first compile_c)"""
    if "tilelang.hexagon" not in sys.modules:
        os.environ.setdefault("TVM_LIBRARY_PATH", f"{TL}/build/lib")
        sys.path[:0] = [str(TL), f"{TL}/3rdparty/tvm/python"]
        import tilelang.hexagon  # noqa: F401


def compile_c(text, out, off=(), limit=600, entry="program", specs=None, params=None):
    """-> path of the C file (beside it lowering-manifest.json), compiled in a child of this process; raises RuntimeError with HexTile's message"""
    hextile()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "program.py").write_text(text)
    pid = os.fork()
    if not pid:
        try:
            fd = os.open(out / "message", os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
            os.dup2(fd, 1), os.dup2(fd, 2)
            os.environ["TILELANG_HEXAGON_OPTIN_DISABLE"] = ",".join(off)
            signal.alarm(limit)
            spec = importlib.util.spec_from_file_location("pick_program", out / "program.py")
            k = importlib.util.module_from_spec(spec)
            sys.modules["pick_program"] = k
            spec.loader.exec_module(k)
            getattr(k, entry).compile(output_dir=str(out / "gen"), tensor_specs=specs or dict(d=dict(shape=[64], dtype="float32")), **(params or {}))
            os._exit(0)
        except BaseException as e:
            os.write(2, f"\n{type(e).__name__}: {e}".encode())
            os._exit(1)
    if os.waitpid(pid, 0)[1]:
        raise RuntimeError("HexTile: " + ((out / "message").read_text().strip() or "ended by the time limit"))
    return out / "gen/generated.c"


# ---- right or wrong
def error(got, want, dtype):
    """NMSE as ggml's test-backend-ops counts it, on the values that are asked for (want is a number); inf where another value should be, or the other way round.
    A float16 result is compared with the answer rounded to float16; -inf may be stored as the lowest float16; an answer that no normal number of the type holds counts as 0."""
    m = ~np.isnan(want)
    g, w = got[m].astype(np.float64), want[m].astype(np.float64)
    tiny = 2. ** -14 if dtype == "float16" else 2. ** -126
    if dtype == "float16":
        g = np.where((g == -65504) & np.isneginf(w), w, g)
    small = (np.abs(w) < tiny) & (np.abs(g) <= tiny)
    g, w = np.where(small, 0, g), np.where(small, 0, w)
    f = np.isfinite(w)
    if np.isnan(g).any() or not np.array_equal(g[~f], w[~f]) or not np.isfinite(g[f]).all():
        return math.inf
    s = (w[f] ** 2).sum()
    e = ((g[f] - w[f]) ** 2).sum()
    return float(e / s if s else e)


def answers(want, dtype):
    """the answers as float32, rounded to the type of the buffer first"""
    with np.errstate(over="ignore", under="ignore"):
        return (want.astype(np.float16) if dtype == "float16" else want).astype(np.float32)


class Host:
    """the C of a program on this machine: HVX registers in plain C (tw_gen/host)"""
    def __init__(s, c, block, call, variant, folder):
        so = Path(folder) / "k.so"
        q = subprocess.run(["gcc", "-O1", "-march=native", "-ffp-contract=off", "-w", "-shared", "-fPIC", "-DARENA=(64<<20)", f"-I{ROOT}/tw_gen/host", f'-DGENERATED="{c}"', "-o", so, ROOT / "tw_gen/host/run.c", "-lm"], capture_output=True, text=True)
        if q.returncode:
            raise RuntimeError("gcc: " + q.stderr)
        l = s.l = ctypes.CDLL(str(so))
        l.address_of.restype, l.size_of.restype = ctypes.c_void_p, ctypes.c_size_t
        l.run.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        s.d = np.zeros(4096, np.float32)
        s.block, s.bufs = block, {}
        if s.go(0):
            raise RuntimeError("the buffers do not fit")
        names, bs = list(block.given), buffers(call, variant)
        if l.buffers() != len(bs) + 1:
            raise RuntimeError(f"{l.buffers() - 1} buffers made for {len(bs)}")
        for k, (n, shape, dt, *_, lanes) in enumerate(bs):
            size = l.size_of(k + 1)
            assert size == math.prod(shape) * lanes * SIZE[dt], f"{n}: {size} bytes for {lanes} x {shape} {dt}"
            s.bufs[names[int(n[6:])]] = np.frombuffer((ctypes.c_char * size).from_address(l.address_of(k + 1)), dict(float16=np.float16, float32=np.float32, int32=np.int32)[dt])

    def go(s, reps): return s.l.run(s.d[1024:].ctypes.data, 256, reps, 0, 0)

    def check(s, loads, limit):
        bad, worst = [], {}
        for kind, ins, wants in loads:
            for n, x in s.bufs.items():
                x[:] = 7 if x.dtype == np.int32 else np.nan
                if n in ins:
                    x[:] = ins[n].reshape(-1)
            keep = {n: s.bufs[n].copy() for n in ins if n not in wants}
            rc = s.go(1)
            bad += [f"{kind}: status {rc}"] if rc else []
            bad += [f"{kind}: two threads write one place"] if s.l.conflicts_() else []
            bad += [f"{kind}: written outside a buffer"] if s.l.guards() else []
            bad += [f"{kind}: the input {n} is changed" for n, x in keep.items() if x.tobytes() != s.bufs[n].tobytes()]
            for n, w in wants.items():
                dt = s.bufs[n].dtype.name
                e = worst[f"{kind} {n}"] = error(s.bufs[n], answers(w.reshape(-1), dt), dt)
                if not e <= limit:
                    bad.append(f"{kind}: {n} NMSE {e:.2e} > {limit:g}")
        return bad, worst


def initial(block, loads):
    """the contents that a program needs before it runs: inputs, and zeros beside the diagonal of a diagonal output"""
    T = block.p["tensors"]
    diag = {t.param for t in T.values() if t.fmt == "diag"}
    out = []
    for kind, ins, wants in loads:
        read = {T[q].param for q in block.inputs}
        out.append((kind, {n: x for n, x in ins.items() if n in read or n in diag}, wants))
    return out


def dump(x): return json.dumps(x, sort_keys=True)
