"""The last step of pick.py: the whole kernels with the chosen variants, on the phone.  What one block alone cannot show: a value that hexagon-clang gets wrong only in the whole function, the size of
the function, blocks that push each other out of the caches.

    candidates(now, us, stack, base)            [(names, options)]: the chosen variants and, where that is another choice, those with the least stack within 10 % of each block's time, both with the
                                                options of the package and with -disable-handle-qfp beside them (the pass of hexagon-clang that is known to break kernels)
    make(job)                                   one of them -> object file, buffers
    inputs(job)                                 inputs and answers of the kernel (tw_gen/whole_cases.py)
    exchanged(now, us, base)                    more of them, when none of those is right: one block at a time with its next variant
    best(candidates, results, tie)              the fastest one that is right; within the noise the first of the list"""
import inspect
import math
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [p for p in (str(HERE), str(ROOT / "tw_gen"), str(ROOT / "tw_kernel")) if p not in sys.path]
import bench as B  # noqa: E402
import cases  # noqa: E402
import choice  # noqa: E402
import whole as KN  # noqa: E402

QFP, LEAN, DIRTY = "-disable-handle-qfp", 1.10, 16 << 20                      # DIRTY: bytes of the DDR scratch that are filled before a run
MOST, LOADS = (16 << 20, 40 << 20), 32 << 20                                  # bytes of the tensors of a call: two shapes; bytes of all inputs and answers of a shape
UNTIMED = "right, no valid time"
name = lambda s: s.removesuffix("_ddr").lower()
size = lambda s: math.prod(s["shape"]) * (2 if s["dtype"] == "float16" else 4)


def candidates(now, us, stack, base):
    lean = {q: min((v for v in us[q] if us[q][v] <= LEAN * us[q][n]), key=lambda v: (stack(q, v), us[q][v])) for q, n in now.items()}
    sets = [now] + ([lean] if lean != now else [])
    return [(s, o) for o in ([tuple(base)] if QFP in base else [tuple(base), (*base, QFP)]) for s in sets]


def specs(job):
    example, arch, shape, plan, names = job
    with choice.given(names):
        x = next(KN.kernels(example, arch, [shape], {KN.tag(shape): plan}))
    return x


def shapes_of(example, arch, shapes, plans, names, pool):
    """the largest shape whose tensors take at most MOST[0] bytes (else the smallest one), and the two largest ones of at most MOST[1]: what a small shape does not show"""
    n = [sum(map(size, x.specs.values())) for x in pool.map(specs, [(example, arch, s, plans[KN.tag(s)], names) for s in shapes])]
    fit = lambda most: [i for b, i in sorted(((b, i) for i, b in enumerate(n) if b <= most), reverse=True)]
    return [shapes[i] for i in dict.fromkeys([*(fit(MOST[0]) or [n.index(min(n))])[:1], *fit(MOST[1])[:2]])]


def exchanged(now, us, base):
    """[(names, options)]: one block at a time with its next variant, the fastest that is not now[block]; for when no candidate is right"""
    other = {q: min((v for v in us[q] if v != n and us[q][v] <= LEAN * us[q][n]), key=us[q].get, default=None) for q, n in now.items()}
    return [(dict(now, **{q: v}), tuple(base)) for q, v in other.items() if v]


WRAP = """#include "self/runtime.h"
#include "pick_core.h"
#include <qurt.h>
#include <string.h>
#define {entry} whole_{key}
#include "{c}"
/* the program of the runner: the tensors of the kernel are its buffers.  The memory it works in holds NaN at the start, as after another program: nothing may be taken from it */
self_status pick_{key}(self_buffer d, int32_t reps, int32_t w, self_runtime *rt, void *ddr, size_t ddr_bytes, void *vtcm, size_t vtcm_bytes) {{
    size_t at = 0; self_buffer b[{n}]; self_status s = SELF_OK; (void)d; (void)w;
{alloc}
    at = (at + 4095) / 4096 * 4096;
    if (reps > 0) {{ memset((char *)ddr + at, 0xFF, ddr_bytes - at < {dirty} ? ddr_bytes - at : {dirty}); memset(vtcm, 0xFF, vtcm_bytes);
        qurt_mem_cache_clean((qurt_addr_t)0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);      /* no such line may be written back over what DMA puts there */ }}
    for (int32_t i = 0; s == SELF_OK && i < reps; ++i) s = whole_{key}({args}, rt, (char *)ddr + at, ddr_bytes - at, vtcm, vtcm_bytes);
    return s;
}}
"""


def make(job):
    """(key, {tensor: spec} in the order of the kernel, None or why there is no object file)"""
    import phone
    key, example, arch, shape, plan, names, options, work, limit = job
    d = work / "final" / key
    try:
        with choice.given(names):
            x = next(KN.kernels(example, arch, [shape], {KN.tag(shape): plan}))
        c = B.compile_c(x.text, d, choice.build(example, arch)["off"], 600, x.entry, x.specs, x.params)
        head, = re.findall(rf"^self_status {x.entry}\(([^)]*)\)", c.read_text(), re.M)
        ps = [p.split() for p in head.split(",")]
        bufs = [re.sub(r"_\d+$", "", p[1]) for p in ps if p[0] == "self_buffer"]
        assert sorted(bufs) == sorted(x.specs), f"tensors {bufs}, expected {sorted(x.specs)}"
        args, k = [], 0
        for p in ps:
            if p[1] == "*hx_runtime":
                break
            if p[0] == "self_buffer":
                args.append(f"b[{k}]")
                k += 1
            else:
                args.append(str(int(x.params.get(re.sub(r"_\d+$", "", p[1]), 6))))                  # the number of workers
        alloc = "\n".join(f"    if (s == SELF_OK) s = pick_alloc(ddr, ddr_bytes, &at, {size(x.specs[b])}, {'SELF_F16' if x.specs[b]['dtype'] == 'float16' else 'SELF_F32'}, 128, &b[{i}]);" for i, b in enumerate(bufs))
        w = d / "wrap.c"
        w.write_text(WRAP.format(entry=x.entry, key=key, c=c.resolve(), n=len(bufs), alloc=alloc, dirty=DIRTY, args=", ".join(args)))
        phone.Kit(arch).whole(key, w, options, work / f"o-{arch}", limit)
        return key, {b: x.specs[b] for b in bufs}, None
    except (RuntimeError, OSError, AssertionError, phone.subprocess.SubprocessError) as e:
        return key, None, f"{type(e).__name__}: {e}"


def inputs(job):
    """(call id, (buffers, loads)): as many kinds as LOADS allows, the normal input of the operator (the first of its list), then the one with the most cases of masked values
    and zero rows, then those with other cases; the one with the most cases alone, if there is room for one only"""
    import whole_cases as W
    cid, example, shape, spec, least = job
    per, left, seen, loads = sum(map(size, spec.values())), list(W.kinds(example)), set(), []
    made = {k: W.case(example, shape, k) for k in left}
    sign = {k: cases.special((k, dict(made[k][0]))) for k in left}
    n = max(least, LOADS // per)
    normal = left[:1] if n > 1 else []
    left = normal + sorted(left[len(normal):], key=lambda k: -sum(1 in c for c in sign[k]))                     # 1: some, not all
    for turn in range(n):
        if not left:
            break
        k = left[0] if turn < 2 else next((k for k in left if sign[k] not in seen), left[len(left) // 2])
        left.remove(k)
        seen.add(sign[k])
        a, r = made[k]
        for n, s in spec.items():
            v = a.get(name(n), r.get(name(n)))
            assert v is not None and v.size == math.prod(s["shape"]), f"{example}: tensor {n} {s['shape']}, the inputs have {None if v is None else v.shape}"
        loads.append((k, {n: np.nan_to_num(a[name(n)], nan=0.0, posinf=np.inf, neginf=-np.inf)[None] for n in spec if name(n) in a}, {n: r[name(n)][None] for n in spec if name(n) not in a}))
    return cid, ([(n, math.prod(s["shape"]), s["dtype"]) for n, s in spec.items()], loads)


def best(cs, got, tie):
    """got: per candidate None or its us -> index"""
    t = [g for g in got if g is not None]
    return next((i for i, g in enumerate(got) if g is not None and g <= min(t) * (1 + tie)), None) if t else None


def weigh(cand, by, arch, work, o, run, measured, rest="--rest 500 --samples 5"):
    """cand: {example: candidates}, by: {example: (example, shapes, .., plans at [5])}, run and measured: of pick.py -> {example: [(us or None, why not)]}; why not: a text, or UNTIMED:
    right, but without a time at the full clocks.  rest: options of the runner"""
    import phone
    code = [WRAP, DIRTY, LOADS, inspect.getsource(make), inspect.getsource(inputs), *((ROOT / f).read_text() for f in ("tw_pick/cases.py", "tw_gen/whole_cases.py", "tw_gen/ops_ref.py"))]
    with ProcessPoolExecutor(o.jobs, initializer=B.hextile) as x:
        at = {(e, n): a for e, cs in cand.items() for n, a in enumerate(shapes_of(e, arch, by[e][1], by[e][5], cs[0][0], x))}
        cid = {k: phone.sha(*code, k[0].read_text(), a) for k, a in at.items()}
        jobs = [((*k, i), (phone.sha(cid[k], choice.rules_print(), KN.F.schedule_of(k[0]).read_text(), sorted(c.items()), op, arch), k[0], arch, a, by[k[0]][5][KN.tag(a)], c, op, work, 600))
                for k, a in at.items() for i, (c, op) in enumerate(cand[k[0]])]
        made = dict(zip([j[0] for j in jobs], x.map(make, [j[1] for j in jobs])))
        ok = [k for k, m in made.items() if not m[2]]
        out = work / f"final-{arch}-{phone.sha(sorted(made[k][0] for k in ok))}"
        if not (out / "pkg.sha256").exists():
            calls = dict(x.map(inputs, [(cid[k], k[0].stem, at[k], next(made[m][1] for m in ok if m[:2] == k), 1 if k[1] else 3) for k in dict.fromkeys(m[:2] for m in ok)]))
            phone.Kit(arch).package([(made[k][0], cid[k[:2]], made[k][0], work / f"o-{arch}" / f"{made[k][0]}.o") for k in ok], calls, out, o.jobs)
    print(f"package {out}: " + ", ".join(f"{e.stem} {KN.tag(s)}" for (e, _), s in at.items()), flush=True)
    if o.phone:
        os.environ["ARGS"] = rest
        run(out, o.phone)
        del os.environ["ARGS"]
    res, got = measured(out, {made[k][0]: cases.TF.NMSE[k[0].stem] for k in ok}), {}
    for e, cs in cand.items():
        got[e] = []
        for i in range(len(cs)):
            ts, no, wrong = [], None, None
            for (key, _, why), a in [(made[e, n, i], at[e, n]) for n in range(3) if (e, n) in at]:
                r = res.get(key, [])
                clock = max((y["hmx"] for y in r if y["us"] and not y["noisy"]), default=0)
                t, bad = [y["us"] for y in r if y["us"] and not y["noisy"] and y["hmx"] == clock], [b for y in r for b in y["wrong"]]
                wrong = wrong or (f"{KN.tag(a)}: not built: {why}" if why else f"{KN.tag(a)}: {bad[0]}" if bad else None if r else f"{KN.tag(a)}: no result")
                no = no or (None if t else UNTIMED)
                ts.append(float(np.median(t)) if t else 0)
            got[e].append((None, wrong or no) if wrong or no else (math.exp(sum(map(math.log, ts)) / len(ts)), None))
    return got
