"""A kernel whose inner loop has data as bounds, under many masks: small shapes on the simulator, FP64 reference, and bit by bit against the kernel that computes every column.  No phone.
usage: python -B test_masks.py <new output dir> [--blocks blocks.json] [--code dir] [--only plan ...] [--wrong]
--code: *.py in that directory take the place of the earlier block code (default: reference/range/blocks).   --wrong: deliberate mistakes; every one of them must be found.
Per mask: the runs of test_small.py (three timings, one control without the waits of the compiler) must give the same bits."""
import json
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import test_small as T
from generate import generate
import common as C

W, REF = T.W, T.W / "reference/range"
# (shape, block sizes, steps with delays, slots); legal with 1, 2, ... K/V blocks per head
F, L_, M, V, X, O, Y = "fetch_k+fetch_v", "layout_q+fetch_q+layout_k", "multiply_qk", "layout_v", "softmax", "multiply_pv+invert_sums+normalize", "convert_out+write_out"
PLANS = {
    "serial": ((200, 4, 2), (96, 128), [(F, 0), (L_, 0), (M, 0), (V, 0), (X, 0), (O, 0), (Y, 0)], [1] * 6),                      # S no multiple of 32: the other layout of K
    "shift": ((200, 4, 2), (64, 64), [(F, 0), (L_, 1), (X, 2), (M, 1), (Y, 3), (O, 2), (V, 1)], [2, 2, 2, 1, 2, 2]),               # up to four K/V blocks, last query block short
    "s4096": ((224, 4, 2), (64, 64), [(F, 0), (V, 1), (Y, 3), (O, 2), (L_, 0), (X, 1), (M, 0)], [1, 2, 2, 1, 2, 2]),                # order of the plan for S=4096, strips of K
    "s1024": ((192, 8, 2), (96, 192), [(F, 0), (O, 2), (L_, 0), (X, 1), (M, 0), (Y, 2), (V, 0)], [1, 1, 1, 1, 2, 1]),               # one K/V block per head, its length differs per segment
    "wide": ((290, 2, 1), (160, 64), [(F, 0), (V, 1), (L_, 0), (X, 1), (M, 0), (Y, 2), (O, 1)], [2, 2, 1, 1, 2, 1])}                 # five K/V blocks, one head, two heads per group
# what must be found: (text in kernel.py or find_range, what it becomes)
WRONG = {"one group of columns too few at the end": ("kv_rows_last = H.scalar(\"int32\", H.min(H.max(H.align_up(kv_range[1], 64), kv_rows_first + 64), S))", "kv_rows_last = H.scalar(\"int32\", H.min(H.max(H.align_up(kv_range[1], 64) - 64, kv_rows_first + 64), S))"),
         "end not rounded, one column too few": ("H.max(H.align_up(kv_range[1], 64), kv_rows_first + 64)", "H.max(kv_range[1] - 1, kv_rows_first + 1)"),
         "start one group too late": ("kv_rows_first = H.scalar(\"int32\", kv_range[0] // 64 * 64)", "kv_rows_first = H.scalar(\"int32\", H.min(kv_range[0] // 64 * 64 + 64, (S - 1) // 64 * 64))"),
         "one block too few": ("H.ceildiv(kv_rows_last - kv_rows_first, BC))", "H.max(H.ceildiv(kv_rows_last - kv_rows_first, BC) - 1, 1))"),
         "mask window not moved": ("mask_rows[:, kv_rows_start:", "mask_rows[:, kv_rows_start - kv_rows_first:"),
         "rescale left out": (", prefix=(rescale[unit % 2], acc[(unit - 1) % 2])", ""),
         "range of the segment before": ("find_range(mask_rows, kv_range, q_rows, S)\n        # kv_range", "if segment == 0:\n            find_range(mask_rows, kv_range, q_rows, S)\n        # kv_range"),
         "range from the first rows only": ("find_range(mask_rows, kv_range, q_rows, S)", "find_range(mask_rows, kv_range, H.min(q_rows, 32), S)")}      # counting the padding of the mask rows only makes the range wider: the result stays right, single/check.sh finds it


def plan(name, old=False):
    shape, (br, bc), steps, slots = PLANS[name]
    return dict(shape=dict(zip(("S", "H", "KVH"), shape)), tiles=dict(BR=br, BC=bc), ring_slots=dict(zip(T.RINGS, slots)),
                steps=[dict(blocks=(s + "+fetch_mask" * (old and s == F)).split("+"), delay=d) for s, d in steps])


def compiled(d, op, p, blocks, code, change=None):
    d.mkdir(parents=True)
    generate(W / T.OPS[op]["skeleton"], blocks, p, code, d / "kernel.py")
    if change:
        t = (d / "kernel.py").read_text()
        assert change[0] in t, f"nothing to change: {change[0]}"
        (d / "kernel.py").write_text(t.replace(*change))
    T.sh([sys.executable, "-B", T.HERE / "build.py", d / "kernel.py", d / "gen"], d / "gen.log", env=T.ENV, cwd=T.TL)
    shape = tuple(p["shape"].values())
    T.link(op, shape, d / "gen/generated.c", d)
    text, d_n = re.subn(r"hx_hmx_hazard_wait\(&hx_hmx_scope", "hx_skip(&hx_hmx_scope", (d / "gen/generated.c").read_text())
    (d / "control.c").write_text(text)
    if not change:
        T.link(op, shape, d / "control.c", d, "control.elf")
    return d


def run(d, req, tag, elf="sim", mode=1, fill=18):
    """(output tensors, None) or (None, message)"""
    out, log = d / f"{tag}.{elf}{mode}{fill}.out", d / f"{tag}.{elf}{mode}{fill}.log"
    try:
        T.sh([T.T / "hexagon-sim", "--mv81", "--quiet", d / f"{elf}.elf", "--", mode, fill, 0, req, out], log, timeout=900)
    except Exception as e:
        return None, f"运行出错：{str(e)[-200:]}"
    return (out, None) if "status 0 " in log.read_text() else (None, f"运行出错：{log.read_text()[-200:]}")


def request(name, mask, out):
    p, key = plan(name), f"{name}/{mask}"
    T.FA.CASES[key] = dict(**p["shape"], par=p["tiles"], mask=mask)
    head, data = T.FA.make(key)[-2:]
    f = out / f"{name}-{mask}.request"
    f.write_bytes(head + data)
    return key, f


def products(log):
    return int(re.search(r"products (\d+)", log.read_text())[1])


if __name__ == "__main__":
    a = sys.argv[1:]
    get = lambda n, d: Path(a[a.index(n) + 1]).resolve() if n in a else d
    out, blocks, code = Path(a[0]).resolve(), get("--blocks", REF / "blocks.json"), get("--code", None)
    out.mkdir(parents=True)
    C.assume(REF / "assumed.json")
    given, code = code, out / "code"
    shutil.copytree(W / "runs/fill-1/round1", code)
    for f in (given or REF / "blocks").glob("*.py"):
        shutil.copy(f, code)
    names = [n for n in PLANS if n in a] or list(PLANS)
    all_masks = list(T.FA.masks(8, T.FA.np.random.default_rng(0)))
    bad, rows = 0, {}
    with ThreadPoolExecutor(40) as ex:
        if "--wrong" in a:
            todo = {(n, w): ex.submit(compiled, out / n / re.sub(r"\W+", "-", w), "fa_range", plan(n), blocks, code, c) for n in names for w, c in WRONG.items()
                    if c[0] in generate(W / "../examples/fa_prefill_range.py", blocks, plan(n), code, out / "look" / n / "kernel.py") .kernel("")}
            reqs = {(n, m): request(n, m, out) for n in names for m in all_masks}
            runs = {(n, w, m): ex.submit(run, d.result(), reqs[n, m][1], m, fill=99, mode=7) for (n, w), d in todo.items() for m in all_masks}
            for w in WRONG:
                hit = []
                for (n, w2, m), f in runs.items():
                    if w2 == w:
                        o, e = f.result()
                        if e or not T.FA.judge(reqs[n, m][0], reqs[n, m][1], o).startswith("OK"):
                            hit.append(f"{n}/{m}")
                print(f"{'查出' if hit else '没有查出'}  {w}：{len(hit)} 个用例失败，例 {hit[:4]}", flush=True)
                rows[w], bad = hit, bad + (not hit)
        else:
            new = {n: ex.submit(compiled, out / n / "new", "fa_range", plan(n), blocks, code) for n in names}
            old = {n: ex.submit(compiled, out / n / "all-columns", "fa", plan(n, True), W / "runs/trans-20261216/fa/blocks.json", W / "runs/fill-1/round1") for n in names}
            reqs = {(n, m): request(n, m, out) for n in names for m in all_masks}
            WAYS = (("sim", 1, 18), ("sim", 0, 18), ("sim", 7, 99), ("control", 1, 18))
            got = {(n, m): [ex.submit(run, new[n].result(), reqs[n, m][1], m, *x) for x in WAYS] for n in names for m in all_masks}
            was = {(n, m): ex.submit(run, old[n].result(), reqs[n, m][1], m) for n in names for m in all_masks}
            for (n, m), fs in got.items():
                (key, req), outs, (o, e0) = reqs[n, m], [f.result() for f in fs], was[n, m].result()
                err = next((e for _, e in outs if e), None)
                bits = [x.read_bytes() for x, _ in outs] if not err else []
                r = err or T.FA.judge(key, req, outs[0][0])
                same = bits and len(set(bits)) == 1
                like = bits and o and o.read_bytes() == bits[0]
                work = "" if err or not o else f"矩阵任务 {products(outs[0][0].with_suffix('.log'))} / {products(o.with_suffix('.log'))}"
                good = r.startswith("OK") and same and (like or m not in ("finite", "zero"))
                bad += not good
                rows[f"{n}/{m}"] = dict(ok=bool(good), verdict=r, same_bits_in_all_runs=bool(same), same_bits_as_all_columns=bool(like), all_columns=e0 or T.FA.judge(key, req, o), work=work)
                print("通过" if good else "失败", f"{n}/{m}", r, "四次相同" if same else "几次不同", "与算全部列逐位相同" if like else "与算全部列不逐位相同", work, "" if r == rows[f"{n}/{m}"]["all_columns"] else f"算全部列：{rows[f'{n}/{m}']['all_columns'][:60]}", flush=True)
    (out / "result.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
    print("全部通过" if not bad else f"{bad} 项不通过")
    sys.exit(bool(bad))
