"""Serial program (dependences) + block records (LLM) + calibration (hardware) -> input of tw_opt/joint.py -> schedule.
usage: python3 to_solver.py blocks.json [--shape S=960,H=32,KVH=8 ...] [--calib calib-H.json] [--skeleton fa_serial.py] [--out plan.json]
       [--load name] [--assume prices.json]

No block name and no operator appears here.  What the rules below cannot derive is stated by the human in the skeleton:
FIXED_SLOTS, SAME_SLOTS, MAX_SLOTS, AHEAD, STEPS, CLEAR_ON_SHORT, COEFFICIENTS, SHAPES, LOADS.
A loop whose bounds are data (within= in the serial program) has no length before it runs.  Its length per outer block is then an input, the load: LOADS gives the bounds
as formulas per load, --load picks one.  The load changes times only; a schedule is taken only if it is legal for every possible number of inner blocks."""
import argparse
import ctypes
import itertools
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
import numpy as np
import common as C
from check import check

HW = Path(__file__).resolve().parents[2] / "hexagon-build/results/dev-hw-calib-20261215"
sys.path.insert(0, str(HW / "scripts"))
_argv, sys.argv = sys.argv, [sys.argv[0], "--patched"]          # predict.py then uses the calibrated copy of tw_opt (read-only)
import predict as PR                                             # its contention formula: scaled, slow, ones, KINDS, part
sys.argv = _argv
J, inverse_copies = PR.J, PR.K.fa_inverse_copies
SMAX, MAX_DELAY, TOP = 2, 4, 5                                    # SMAX: default, MAX_SLOTS in the skeleton overrides it
SLACK, POOL = 2047, 67583                                        # on-chip allocator: alignment slack per buffer, fixed pool
SHAPES = [dict(S=256, H=32, KVH=8), dict(S=512, H=16, KVH=8), dict(S=960, H=32, KVH=8), dict(S=1024, H=32, KVH=8)]


def shapes(sk): return [dict(zip(sk.shape, x)) for x in sk.notes["SHAPES"]] if "SHAPES" in sk.notes else SHAPES


OUTER_CALIB = os.environ.get("TW_CALIB")                           # JSON with prices of the code between the blocks, fitted to whole kernels (calib/fit.py); off: nothing below changes


def calibration(path=None, sk=None):
    """base_calibration, or on top of it the prices of TW_CALIB: "coefficients" replace or add, "contention": false = the engines do not slow each other down."""
    c, cont = base_calibration(path, sk)
    if OUTER_CALIB:
        x = json.loads(Path(OUTER_CALIB).read_text())
        c, cont = {**c, **x["coefficients"]}, cont if x["contention"] else None
    return c, cont


def base_calibration(path=None, sk=None):
    """(coefficients, contention) of the set named by COEFFICIENTS in the skeleton.
    gemm: single-mechanism coefficients WITHOUT contention.  This choice was made AFTER the result of H2 was seen (model/verdict-H2.json: mean error
    42 % with contention = not passed, 5.1 % without), so the 5.1 % is a fit to known data, not a test of the model."""
    h = json.loads(Path(path or HW / "model/calib-H.json").read_text())
    fa, gemm, n = {**h["fa"], **h["fa_patch_terms"]}, {**h["gemm"], **h["gemm_patch_terms"]}, C.THREADS
    # per KiB and thread; the totals in the file are for six threads that share the DDR bandwidth
    more = {"vector:pack_two_buffers": n * gemm["pack:kib2"], "vector:unpack_kib_to_ddr": n * gemm["vector:unpack_ddr_kib"],
            "vector:pack_one_buffer": gemm["vector:pack_act1"] / 4, "vector:unpack_kib_onchip": gemm["vector:unpack_vtcm"] * 4, **C.MEASURED}      # measured per 4 KiB and per 1/4 KiB
    if sk and sk.notes.get("COEFFICIENTS") == "gemm":
        return {**fa, **gemm, **more, "coordinator:dispatch_stream": gemm["coordinator:fork_join"], "coordinator:unit": 0.0}, None
    return {**gemm, **more, **fa}, h["contention"]


def mixed():
    """mixed.c next to the sim.c of the tw_opt in use."""
    src = Path(__file__).with_name("mixed.c")
    out = Path(tempfile.gettempdir()) / f"tw_opt-{os.getuid()}" / f"mixed-{int(src.stat().st_mtime)}-{int(J.SRC.stat().st_mtime)}.so"
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        tmp = out.with_suffix(f".{os.getpid()}")
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", f'-DSIM="{J.SRC}"', "-o", str(tmp), str(src), "-lm"], check=True)
        tmp.rename(out)
    lib = ctypes.CDLL(str(out))
    lib.best_mixed.restype, lib.total.restype = ctypes.c_long, ctypes.c_double
    return lib


def schedules(p):
    """J.schedules(p) for problems with a delay range per step: the same list in the same order.  Delays that no order can make legal are dropped before the loop over the orders."""
    n, chains = len(p.names), J.groups(p)
    box = [sorted(set.intersection(*(set(p.lag_box[x]) for x in c))) for c in chains]
    g = np.array(list(itertools.product(*box)), np.int16).reshape(-1, len(chains))
    lags = np.zeros((len(g), n), np.int16)
    for k, c in enumerate(chains):
        lags[:, c] = g[:, [k]]
    lags = lags[np.lexsort(lags.T[::-1])]
    ok = np.ones(len(lags), bool)
    for a, x, d, _ in p.deps:
        ok &= lags[:, x] - lags[:, a] + d >= 0
    for _, w, users, most in p.bufs:
        for u in users:
            ok &= lags[:, u] - lags[:, w] <= most
    lags, S, G, N = lags[ok], [], [], []
    step = {x: k for k, c in enumerate(chains) for x in c}
    # distinct conditions between steps; inside one step the order is fixed, so they hold for all orders or for none
    inside = [(a, x, d) for a, x, d, _ in p.deps if step[a] == step[x]]
    between = sorted({(step[a], step[x], d) for a, x, d, _ in p.deps if step[a] != step[x]})
    if any(d < (0 if chains[step[a]].index(a) < chains[step[a]].index(x) else 1) for a, x, d in inside):
        lags = lags[:0]
    gap = {(a, x, d): lags[:, chains[x][0]] - lags[:, chains[a][0]] + d for a, x, d in between}
    smax = np.array([b[3] for b in p.bufs], np.int32)
    for perm in itertools.permutations(range(1, len(chains))) if len(lags) else ():
        at = {k: i for i, k in enumerate((0, *perm))}
        ok = np.ones(len(lags), bool)
        for (a, x, d), y in gap.items():
            ok &= y >= (0 if at[a] < at[x] else 1)
        if not ok.any():
            continue
        seq = sum((chains[k] for k in (0, *perm)), [])
        pos, g = {x: k for k, x in enumerate(seq)}, lags[ok].astype(np.int32)
        need = np.ones((len(g), len(p.bufs)), np.int32)
        for b, (_, w, users, _m) in enumerate(p.bufs):
            for u in users:
                need[:, b] = np.maximum(need[:, b], g[:, u] - g[:, w] + (0 if pos[u] < pos[w] else 1))
        keep = (need <= smax).all(1)
        g, need = g[keep], need[keep]
        S.append((seq, g - g.min(1, keepdims=True), need))
    S.sort(key=lambda x: x[0])
    cat = lambda a, w: np.concatenate(a) if a else np.zeros((0, w), np.int32)
    p.space = cat([np.tile(np.array(q, np.int32), (len(g), 1)) for q, g, _ in S], n), cat([g for _, g, _ in S], n), cat([m for *_, m in S], len(p.bufs))
    o = np.lexsort((p.space[1].sum(1), p.space[2].sum(1)))
    p.space = tuple(J.I(a[o]) for a in p.space)
    return p.space


# TW_SCHED=fast: the vectorized enumeration below instead of tw_opt's (same list, same order; much faster for 8+ steps).  Off: unchanged.
SCHEDULES = (lambda p: schedules(p)) if os.environ.get("TW_SCHED") == "fast" else (lambda p: J.schedules(p))


class Model:
    def __init__(self, sk, info, load=None):
        self.sk, self.info, self.cache, self.common = sk, info, {}, {}
        if sk.within:
            self.load_name = load or next(iter(sk.notes["LOADS"]))
            self.load = sk.notes["LOADS"][self.load_name]
        n, B = sk.notes, sk.blocks
        self.fixed, self.smax = n["FIXED_SLOTS"], n.get("MAX_SLOTS", SMAX)
        self.outer = [b for b in B if B[b].place == "outer"]              # run before the pipeline of a segment: only their time and their buffers count
        assert n["STREAM"] and sorted(sum(n["STEPS"], []) + self.outer) == sorted(B), "STEPS must hold every block once"
        # items in the order of STEPS; a block that runs one head ahead has an extra first instance in front of everything
        self.items = [(b, True) for b in n["AHEAD"]] + [(b, False) for s in n["STEPS"] for b in s]
        self.ix = {b: i for i, (b, first) in enumerate(self.items) if not first}
        self.chains = [list(range(len(n["AHEAD"])))] + [[] for _ in n["STEPS"][1:]]
        for k, s in enumerate(n["STEPS"]):
            self.chains[k] += [self.ix[b] for b in s]
        self.engine = [C.ENGINES[info[b]["engine"]] for b, _ in self.items]
        # the block that starts a new version of a buffer; blocks after it that update it in place count as readers and as sources of what comes later (sk.source)
        mine = {w for b in B for w in B[b].writes if w not in sk.tensors and b not in self.outer}
        self.writer = {w: next((b for b in sk.writers(w) if B[b].place == "unit"), sk.writers(w)[0]) for b in B for w in B[b].writes if w in mine}
        self.readers = {w: [b for b in B if w in sk.reads(B[b]) and b != x] for w, x in self.writer.items()}
        # slot rings chosen by the solver: written once per unit, not a state, not fixed; same writer and readers -> one ring
        rings = {}
        for w, x in self.writer.items():
            if w not in self.fixed:
                assert B[x].place == "unit" and w not in sk.carried(), f"{w}: needs an entry in FIXED_SLOTS"
                rings.setdefault((x, tuple(self.readers[w])), []).append(w)
        self.rings = [(x, rs, ws) for (x, rs), ws in rings.items()]
        self.waits = {b: self.wait_kinds(b) for b in B if b not in self.outer}
        code = lambda e: compile(str(e), "<block>", "eval")
        self.code = {b: dict(work=[(w["op"], code(w["amount"])) for w in r["work"]], split=code(r.get("parallel", 1)),
                             memory={k: code(e) for k, e in {**r["memory"], **r["temps"]}.items()}) for b, r in info.items()}

    def queue(self, b): return C.ENGINES[self.info[b]["engine"]]

    def wait_kinds(self, b):
        """Waits paid by block b: for each producer on another queue, and for the last reader of each slot ring it refills."""
        src = [x for p in self.sk.reads(self.sk.blocks[b]) if p in self.writer for x, back in self.sk.source(b, p) if back is not None and x != b]
        src += [r for x, rs, _ in self.rings if x == b for r in rs]
        return [q for q in map(self.queue, src) if q and q != self.queue(b)]

    # ---- dependences: only from the serial program and the slot counts ----
    def deps(self, nb):
        B, out = self.sk.blocks, set()
        ahead = lambda b: nb if b in self.sk.notes["AHEAD"] else 0
        first = lambda b: nb - 1 if B[b].place == "post" else 0            # first / last unit of a head in which the block runs
        last = lambda b: 0 if B[b].place == "pre" else nb - 1
        unit = lambda b: B[b].place == "unit"
        for w, x in self.writer.items():
            ups = [b for b in self.sk.writers(w) if B[b].place == B[x].place]
            for r in self.readers[w] + [x] * (self.sk.initial(w) is not None):
                for p, back in self.sk.source(r, w):
                    if p != r:
                        out.add((self.ix[p], self.ix[r], ((back or 0) if unit(p) and unit(r) else first(r) - last(p)) + ahead(p), 0))
                        if back == 0 and p in ups[:-1] and ups[ups.index(p) + 1] != r:                         # the next block that updates it in place comes after r
                            out.add((self.ix[r], self.ix[ups[ups.index(p) + 1]], 0, 0))
                if ahead(x):
                    out.add((self.items.index((x, True)), self.ix[r], 0, 0))
            if w in self.sk.carried():
                out.add((self.ix[x], self.ix[x], 1, 0))
            if w in self.fixed:                                            # the slot is written again after its last reader
                if self.sk.heads[0] is None and not unit(x):
                    continue                                               # written once per pipeline: nobody writes it again before the pipeline is drained
                for r in self.readers[w]:
                    d = self.fixed[w] - (self.sk.source(r, w)[0][1] or 0) if unit(x) else self.fixed[w] * nb + first(x) - last(r) - ahead(x)      # r may read the version before
                    out.add((self.ix[r], self.ix[x], d, 0))
                    if self.queue(r) and self.queue(r) != self.queue(x):   # the main thread learns that r is done from the block that waits for r
                        out |= {(self.ix[c], self.ix[x], d, 1) for o in B[r].writes for c in self.readers.get(o, ()) if not self.queue(c)}
        return sorted(out)

    def delays(self, deps):
        """Delay range per step: a ring of smax slots allows at most smax units between its ends; capped at MAX_DELAY."""
        step = {x: k for k, c in enumerate(self.chains) for x in c}
        far = [0] * len(self.chains)
        for _ in far:
            for a, x, d, _o in deps:
                if d == 0 and step[a] != step[x]:
                    far[step[x]] = max(far[step[x]], far[step[a]] + self.smax)
        return [[0] if step[x] == 0 else range(min(far[step[x]], MAX_DELAY) + 1) for x in range(len(self.items))]

    def problem(self, nb, capacity=C.CAPACITY):
        if nb not in self.cache:
            deps = self.deps(nb)
            bufs = [("+".join(ws), self.ix[x], [self.ix[r] for r in rs] + [self.ix[x]], self.smax) for x, rs, ws in self.rings]
            self.cache[nb] = J.Problem([b + (" (first)" if f else "") for b, f in self.items], self.engine, deps, bufs, [], capacity, lag_box=self.delays(deps),
                                       pins=[(a, b) for c in self.chains for a, b in zip(c, c[1:])])
            SCHEDULES(self.cache[nb])
        return self.cache[nb]

    # ---- costs and memory: formulas of the LLM x calibrated coefficients ----
    def op_us(self, op, c, s, t):
        us = c[C.OPS[op][1]]
        if op in C.ONE_BLOCK and t[self.sk.tiles[0][2]] >= eval(self.sk.tiles[0][1], C.ENV, dict(s)):
            us *= C.ONE_BLOCK[op]
        if op == "invert_row" and C.OPS[op][1] not in C.MEASURED:            # code generator: vector loads whose length is not a known constant stay calls
            us += inverse_copies(eval(self.sk.tiles[0][1], C.ENV, dict(s)), t[self.sk.tiles[0][2]]) * c["coordinator:inverse_copy"]
        return us

    def work_us(self, b, c, s, t, v):
        """Time of the work itself, without submits, waits and start-up."""
        k = self.code[b]
        each = sum(eval(a, C.ENV, v) * self.op_us(op, c, s, t) for op, a in k["work"])
        each *= C.ceildiv(int(eval(k["split"], C.ENV, v)), C.THREADS) if self.info[b]["engine"] == "vector" else 1
        return each + sum(c[x] for op, a in k["work"] if op in C.START and eval(a, C.ENV, v) for x in C.START[op])

    def scales(self, s, t):
        """Scale factors if generate.py will use the matrix_thread form for these block sizes, else None (default form).  Both ask the same function."""
        x = C.matrix_thread(self.sk, self.info, self.sk.scope(s, t)) if "matrix_thread" in C.OUTER else None
        return x if isinstance(x, list) else None

    def count(self, b, v):
        """Products of one run of matrix block b."""
        r = self.info[b]
        each = r.get("each")
        n = len(C.products(r)) or 1
        for e in each if isinstance(each, list) else [each] if each else []:
            n *= int(eval(str(e), C.ENV, v))
        return n

    def phase(self, c, s, t, q, length=None):
        (qv, _, _), (kv, total, bc) = self.sk.tiles
        v0 = {**self.sk.scope(s, t), qv: q}
        n, heads = length or eval(total, C.ENV, v0), eval(self.sk.heads[1], C.ENV, v0)
        nb = C.ceildiv(n, t[bc])
        dur, sub = np.full((len(self.items), heads, nb), -1.0), np.zeros((len(self.items), heads, nb))
        z = lambda k: c["coordinator:" + k]
        wait, submit, start = {1: z("hmx_wait"), 2: z("dma_wait")}, {1: z("hmx_submit"), 2: z("dma_submit")}, {1: c["matrix:job"], 2: c["transfer:job"]}
        if self.scales(s, t) is not None:                         # one store of the main thread posts a whole block: the price of one wait that finds its job finished
            submit[1] = z("hmx_wait")
        by_count = "coordinator:hmx_block" in c                   # TW_CALIB: price of a block and of every product in it, or of posting a block to the matrix thread
        if by_count and self.scales(s, t) is not None:
            submit[1], by_count = z("hmx_post"), False
        for x, (b, first) in enumerate(self.items):
            B, e = self.sk.blocks[b], self.engine[x]
            for j in {"pre": [0], "post": [nb - 1], "unit": range(nb)}[B.place]:
                d = self.work_us(b, c, s, t, {**v0, kv: min(t[bc], n - j * t[bc]), "first": int(j == 0), "last": int(j == nb - 1)})
                w = sum(wait[q_] for q_ in self.waits[b])
                if e:
                    m = z("hmx_block") + z("hmx_product") * self.count(b, {**v0, kv: min(t[bc], n - j * t[bc])}) if by_count and e == 1 else submit[e]
                    d, m = d + start[e], w + m
                else:
                    d, m = d + w + (z("dispatch_stream") if self.info[b]["engine"] == "vector" else 0.0), 0.0
                on = slice(None)
                if first:
                    on = slice(0, 1)
                elif b in self.sk.notes["AHEAD"]:
                    on = slice(0, heads - 1)
                elif B.place == "unit" and self.sk.heads[0] not in B.params and all(nb <= self.fixed.get(w_, 0) for w_ in B.writes) and B.writes[0] not in self.sk.states \
                        and not any(p in self.writer for p in self.sk.reads(B)):
                    on = slice(0, 1)                  # same input for every head and all its slots stay valid: run once
                dur[x, on, j], sub[x, on, j] = d, m
        sub[self.ix[self.sk.notes["STEPS"][0][0]]] += z("unit")
        return dur.reshape(len(dur), -1), sub.reshape(len(sub), -1)

    def bytes(self, s, t):
        """(bytes per slot of each ring, all other on-chip bytes)."""
        v = self.sk.scope(s, t)
        size = {n: int(eval(e, C.ENV, v)) for k in self.code.values() for n, e in k["memory"].items()}
        ring = {w for _, _, ws in self.rings for w in ws}
        x = self.scales(s, t)
        pool = POOL if x is None else len(x) * (256 + SLACK)           # without H.hmx_submit the compiler keeps no pool; one vector pair per scale factor instead
        return [sum(size[w] for w in ws) for _, _, ws in self.rings], sum(x * self.fixed.get(w, 1) for w, x in size.items() if w not in ring) + SLACK * len(size) + pool

    def option(self, c, s, t):
        (_, total, br), _ = self.sk.tiles
        full, tail = divmod(eval(total, C.ENV, self.sk.scope(s, t)), t[br])
        if self.sk.within:
            ph = [(k, *self.phase(c, s, t, q, n)) for (q, n), k in sorted(self.segments(s, t).items(), reverse=True)]
        else:
            ph = [(1 if q != t[br] else full, *self.phase(c, s, t, q)) for q in ([t[br]] if full else []) + ([tail] if tail else [])]
        off = c["coordinator:call"] + (full + bool(tail)) * (c["coordinator:qblock"] + c.get("coordinator:dma_flush", 0.0))        # the latter only with TW_CALIB
        for q, k in ((t[br], full), (tail, 1 if tail else 0)) if self.outer else ():
            off += k * self.outer_us(c, s, t, q)
        if tail:
            v = self.sk.scope(s, {**t, br: tail})
            off += sum(eval(self.code[self.writer[w]]["memory"][w], C.ENV, v) * self.fixed.get(w, self.smax) for w in self.sk.notes["CLEAR_ON_SHORT"]) / 1024 * c["coordinator:tail_kib"]
        return J.Option(tuple(t.values()), ph, *self.bytes(s, t), off)

    # ---- a loop with data as bounds ----
    def segments(self, s, t):
        """The load as {(length of the outer block, length of the inner loop): how often}."""
        (qv, qn, Q), (_, total, _) = self.sk.tiles
        v, g, out = self.sk.scope(s, t), self.sk.within[1], Counter()
        m, n = eval(qn, C.ENV, v), eval(total, C.ENV, v)
        for a in range(0, m, t[Q]):
            w = {**v, f"{qv}_start": a, qv: min(t[Q], m - a)}
            lo, hi = (int(eval(e, C.ENV, w)) for e in self.load)
            lo = lo // g * g                                               # the same rounding as in outer/generate.py
            out[w[qv], min(max(C.align_up(hi, g), lo + g), n) - lo] += 1
        return out

    def outer_us(self, c, s, t, q):
        """Blocks before the pipeline of a segment, one after the other."""
        v, us, z = {**self.sk.scope(s, t), self.sk.tiles[0][0]: q}, 0.0, lambda k: c["coordinator:" + k]
        for b in self.outer:
            e = self.queue(b)
            us += self.work_us(b, c, s, t, v) + (z("dispatch_stream") if self.info[b]["engine"] == "vector" else 0.0)
            us += {0: 0.0, 1: z("hmx_submit") + z("hmx_wait") + c["matrix:job"], 2: z("dma_submit") + z("dma_wait") + c["transfer:job"]}[e]
        return us

    def legal_everywhere(self, most):
        """Schedules that are legal for 1, 2, ... most inner blocks: the number is known at run time only."""
        if most not in self.common:
            seen, rows = set(), None
            for nb in range(1, most + 1):
                key = tuple(sorted({(a, x, min(d, MAX_DELAY + 1), o) for a, x, d, o in self.deps(nb)}))
                if key in seen:
                    continue
                seen.add(key)
                S, G, N = self.problem(nb).space
                here = {a.tobytes() + b.tobytes(): k for k, (a, b) in enumerate(zip(S, G))}
                rows = {k: (S[i], G[i], N[i]) for k, i in here.items()} if rows is None else {k: r for k, r in rows.items() if k in here}
            assert rows, "no schedule is legal for every number of inner blocks"
            S, G, N = (J.I(np.stack(x)) for x in zip(*rows.values()))
            o = np.lexsort((G.sum(1), N.sum(1)))
            self.common[most] = tuple(J.I(a[o]) for a in (S, G, N))
        return self.common[most]

    def packed(self, s, o):
        """Arguments of mixed.c for one option."""
        heads, ph = eval(self.sk.heads[1], C.ENV, self.sk.scope(s, {})), sorted(o.phases, key=lambda x: -x[0] * x[1].clip(0).sum())
        ps = [self.problem(d.shape[1] // heads) for _, d, _ in ph]
        ip, dp, cat, p = J.ip, J.dp_, np.concatenate, ps[0]
        keep = [J.I([d.shape[1] for _, d, _ in ph]), np.cumsum([0] + [d.size for _, d, _ in ph]).astype(np.int64), J.D([k for k, *_ in ph]), J.D(cat([d.ravel() for _, d, _ in ph])),
                J.D(cat([m.ravel() for *_, m in ph])), J.D([J.main_work(p, d, m) for _, d, m in ph]), J.I(np.cumsum([0] + [len(x.deps) for x in ps]))] + [J.I(cat([x.dep[k] for x in ps])) for k in range(4)]
        ptr = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_long)) if a.dtype == np.int64 else dp(a) if a.dtype == np.float64 else ip(a)
        return keep, [len(p.names), ip(p.eng), len(ph), *map(ptr, keep), len(p.bufs), ip(p.bw), ip(p.bs), ip(p.bu)]

    def total(self, s, o, seq, lags, slots):
        keep, args = self.packed(s, o)
        a = [J.I(x) for x in (slots, seq, lags)]
        return o.offset + MIXED.total(*args, *map(J.ip, a), ctypes.c_double(np.inf))

    def search(self, s, t, o, kth):
        """Best order, delays and slots of one option below kth, or None: every legal schedule with every slot vector that fits."""
        most, p = self.units(s, t), self.problem(1)
        (S, G, N), (keep, args), best = self.legal_everywhere(most), self.packed(s, o), None
        for v in sorted(J.slot_vectors(p, o), key=sum, reverse=True):
            val = ctypes.c_double(kth - o.offset)
            at = MIXED.best_mixed(ctypes.c_long(len(S)), *args, J.ip(J.I(v)), J.ip(S), J.ip(G), J.ip(N), ctypes.byref(val))
            if at >= 0:
                kth, best = val.value + o.offset, (S[at].tolist(), G[at].tolist(), N[at].tolist())
        if best is None:
            return None
        seq, lags, need = best
        fits = [v for v in itertools.product(*(range(n, b[3] + 1) for n, b in zip(need, p.bufs))) if sum(a * b for a, b in zip(v, o.slot_bytes)) + o.fixed_bytes <= p.capacity]
        size = lambda v: sum(a * b for a, b in zip(v, o.slot_bytes))
        slots = next(v for v in sorted(fits, key=lambda v: (size(v), sum(v))) if self.total(s, o, seq, lags, v) <= kth * (1 + 1e-9))
        return dict(us=kth, onchip_bytes=size(slots) + o.fixed_bytes, tiles=t, seq=seq, lags=lags, slots=list(slots))

    # ---- time of one plan with contention, as scripts/predict.py ----
    def units(self, s, t): return C.ceildiv(eval(self.sk.tiles[1][1], C.ENV, dict(s)), t[self.sk.tiles[1][2]])

    def time(self, c, s, t, plan):
        if self.sk.within:
            return self.total(s, self.option(c, s, t), plan["seq"], plan["lags"], plan["slots"])
        p, o = self.problem(self.units(s, t)), self.option(c, s, t)
        return o.offset + sum(n * J.simulate(p, d, m, plan["seq"], plan["lags"], plan["slots"]) for n, d, m in o.phases)

    def predict(self, c, cont, s, t, plan):
        mult, us = PR.ones(), self.time(c, s, t, plan)
        if cont is None:
            return float(us), mult
        busy = lambda c, e: sum(n * d[x][d[x] > 0].sum() for n, d, _ in self.option(c, s, t).phases for x in range(len(self.items)) if e is None or self.engine[x] == e)
        for _ in range(3):
            k = PR.scaled(c, mult)
            only = lambda n: {a: x if a.startswith("vector:") and PR.kind(a) == n else 0.0 for a, x in k.items()}
            share = {**{n: busy(only(n), None) for n in PR.KINDS}, "matrix": busy(k, 1), "transfer": busy(k, 2)}
            mult = PR.slow(cont, {e: min(1.0, x / us) for e, x in share.items()})
            us = self.time(PR.scaled(c, mult), s, t, plan)
        return float(us), mult

    def top(self, c, s, tiles):
        """The TOP best block sizes, each with its best order, delays and slots, in falling promise of a cheap bound."""
        opts = []
        for t in tiles:
            o = self.option(c, s, t)
            if sum(o.slot_bytes) + o.fixed_bytes <= C.CAPACITY:
                e = [sum(n * (d[np.array(self.engine) == q].clip(0).sum() + (m.sum() if q == 0 else 0)) for n, d, m in o.phases) for q in (0, 1, 2)]
                opts.append((o.offset + max(e), tuple(t.values()), t, o))
        opts.sort(key=lambda x: x[:2])
        out = []
        for lb, _, t, o in opts:
            kth = out[TOP - 1]["us"] if len(out) >= TOP else np.inf
            if lb >= kth:
                break
            if self.sk.within:
                if x := self.search(s, t, o, kth):
                    out.append(x)
                    out.sort(key=lambda x: (x["us"], x["onchip_bytes"], *x["tiles"].values()))
                continue
            p = self.problem(self.units(s, t))
            p.options = [o]
            if "SAME_SLOTS" in self.sk.notes:
                if x := self.tied(s, p, o, t, kth):
                    out.append(x)
                    out.sort(key=lambda x: (x["us"], x["onchip_bytes"], *x["tiles"].values()))
                continue
            r = J.solve(p, tol=1e-6, start=kth)
            if r.get("seq"):
                sl, size = J.fewest_slots(p, o, r["seq"], r["lags"], list(r["needed_slots"].values()), r["value"])
                out.append(dict(us=r["value"], onchip_bytes=size + o.fixed_bytes, tiles=t, seq=r["seq"], lags=r["lags"], slots=list(sl.values())))
                out.sort(key=lambda x: (x["us"], x["onchip_bytes"], *x["tiles"].values()))
        return out[:TOP]

    def tied(self, s, p, o, t, kth):
        """SAME_SLOTS of the skeleton: the buffers of one group get the same number of slots, so there are few slot vectors.  Best plan of one option below kth, or None."""
        group = {w: k for k, ws in enumerate(self.sk.notes["SAME_SLOTS"]) for w in ws}
        keys = [tuple({group.get(w, w) for w in ws}) for _, _, ws in self.rings]
        assert all(len(k) == 1 for k in keys), "SAME_SLOTS splits a ring"
        names, size = list(dict.fromkeys(keys)), lambda v: sum(a * b for a, b in zip(v, o.slot_bytes))
        all_ = [[dict(zip(names, v))[k] for k in keys] for v in itertools.product(range(1, self.smax + 1), repeat=len(names))]
        room = sorted((v for v in all_ if size(v) + o.fixed_bytes <= p.capacity), key=lambda v: (size(v), sum(v)))
        (S, G, N), (keep, args), best = schedules(p), self.packed(s, o), None
        for v in room:
            val = ctypes.c_double((best[0] if best else kth) - o.offset)
            at = MIXED.best_mixed(ctypes.c_long(len(S)), *args, J.ip(J.I(v)), J.ip(S), J.ip(G), J.ip(N), ctypes.byref(val))
            if at >= 0 and (best is None or val.value + o.offset < best[0] * (1 - 1e-6)):          # more slots must pay: the smallest vector wins a tie
                best = val.value + o.offset, v, at
        if best is None:
            return None
        us, v, at = best
        r = dict(seq=S[at].tolist(), lags=G[at].tolist())
        return dict(us=us, onchip_bytes=size(v) + o.fixed_bytes, tiles=t, seq=r["seq"], lags=r["lags"], slots=list(v))

    def solve(self, c, cont, s):
        """Solve, rescale the coefficients by the contention of the best plan, repeat until nothing changes; then rank all plans seen."""
        tiles = [dict(zip((t[2] for t in self.sk.tiles), x)) for x in C.legal(self.sk, self.info, s)]
        mult, seen = PR.ones(), {}
        for _ in range(4):
            best = self.top(PR.scaled(c, mult), s, tiles)
            if not best:
                raise SystemExit(f"no plan fits for {s}")
            seen.update({json.dumps([x[k] for k in ("tiles", "seq", "lags", "slots")]): x for x in best})
            new = self.predict(c, cont, s, best[0]["tiles"], best[0])[1]
            if max(abs(new[e] - mult[e]) for e in mult) < 1e-3:
                break
            mult = new
        for x in seen.values():
            x["us"] = self.predict(c, cont, s, x["tiles"], x)[0]
        ranked, best = sorted(seen.values(), key=lambda x: (x["us"], x["onchip_bytes"], *x["tiles"].values())), {}
        for x in ranked:
            best.setdefault(tuple(x["tiles"].values()), x)                 # per block size only its best plan
        return dict(shape=s, **(dict(load=self.load_name) if self.sk.within else {}), **self.show(ranked[0]), top3=[self.show(x) for x in list(best.values())[:3]])

    def show(self, x):
        head = {ch[0]: self.sk.notes["STEPS"][k] for k, ch in enumerate(self.chains)}
        return dict(**x, steps=[dict(blocks=head[i], delay=x["lags"][i]) for i in x["seq"] if i in head],
                    ring_slots={"+".join(ws): n for (_, _, ws), n in zip(self.rings, x["slots"])})


MIXED = mixed()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("blocks")
    a.add_argument("--skeleton", default=C.HERE / "fa_serial.py")
    a.add_argument("--calib")
    a.add_argument("--shape", nargs="*", help="S=960,H=32,KVH=8")
    a.add_argument("--out")
    a.add_argument("--load", help="name in LOADS of the skeleton; the first one if left out")
    a.add_argument("--prices", help="library.json of an earlier pipeline run: its recorded prices instead of those of the library")
    a.add_argument("--assume", help="prices of operations that nobody has measured yet: for tests only")
    a = a.parse_args()
    todo = [dict((k, int(v)) for k, v in (y.split("=") for y in x.split(","))) for x in a.shape] if a.shape else None
    if a.assume:
        C.assume(a.assume)
    if a.prices:
        C.recorded(a.prices)
    sk = C.parse(a.skeleton)
    if check(sk, json.loads(Path(a.blocks).read_text()))[0]:
        raise SystemExit("the block records do not pass check.py")
    m, out = Model(sk, C.load(a.blocks), a.load), []
    c, cont = calibration(a.calib, sk)
    for s in todo or shapes(sk):
        r = m.solve(c, cont, s)
        out.append(r)
        print(s, r["tiles"], f"{r['us']:.1f} us (model), {r['onchip_bytes']} bytes on chip")
        print("   top 3:", "; ".join(f"{tuple(x['tiles'].values())} {x['us']:.1f} us" for x in r["top3"]))
        print("   order:", " -> ".join("+".join(x["blocks"]) + f" (delay {x['delay']})" for x in r["steps"]), "\n   slots:", r["ring_slots"])
    if a.out:
        Path(a.out).write_text(json.dumps(dict(status="model only, nothing built or measured", plans=out), indent=1) + "\n")


if __name__ == "__main__":
    main()
