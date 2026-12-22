"""Jobs of the generated FA kernel next to those of the hand-written outer code (fa_prefill_v5, order=3) with the same plan and the same block code.
usage: python -B test_order.py <output dir of test_small.py> <new output dir>        compares the sequence of DMA copies, matrix jobs and worker calls on the simulator"""
import json
import re
import sys
from pathlib import Path

from test_small import ENV, FA, OPS, P, T, TL, W, CASES, link, plan, sh
DIGIT = {"fetch_k": 1, "layout_q": 2, "multiply_qk": 3, "layout_v": 4, "softmax": 5, "multiply_pv": 6, "convert_out": 7}


def trace(elf, d, req, base):
    sh([T / "hexagon-sim", "--mv81", "--quiet", elf, "--", 1, 18, 1, req, d / f"{base}.out"], d / f"{base}.trace", timeout=300)
    sh([T / "hexagon-nm", elf], d / f"{base}.nm")
    name = {f"{int(x.split()[0], 16):x}": re.sub(r"_\d+_callback$", "", x.split()[-1]) for x in (d / f"{base}.nm").read_text().splitlines() if x.endswith("_callback")}
    jobs, waits = [], 0
    for x in (d / f"{base}.trace").read_text().splitlines():
        f = x.split()
        if x.startswith("B "):
            *ddr, chip = (int(a, 16) for a in f[1:])
        elif x.startswith("W "):
            jobs.append(("vector", name[f[1]]))
        elif x.startswith("H "):
            jobs.append(("matrix", "tiles " + " x ".join(f[1:4]), f"prefix {f[4]}"))
        elif x.startswith("D "):
            at = [int(a, 16) for a in f[2:4]]
            i = int(at[0] >= chip and at[0] < chip + (8 << 20))                    # 1: on-chip memory is the source
            t = max(k for k in range(5) if ddr[k] <= at[i])
            jobs.append(("dma", f"{f[1]} bytes", "to" if i else "from", "Q K V mask output".split()[t], at[i] - ddr[t]))
        elif re.match(r"[hd] \d", x):
            waits += 1
    return jobs, waits


def one(name, small, out):
    _, (s, h, kh), (br, bc), _, _ = CASES[name]
    p, d = plan(name), out / name
    d.mkdir()
    seq = "".join(str(DIGIT[x["blocks"][0]]) for x in p["steps"])
    r = p["ring_slots"]
    par = dict(order=3, store=1, BR=br, BC=bc, kn=int(s % bc == 0), sseq=int(seq), slag=int("".join(str(x["delay"]) for x in p["steps"])),
               slots=int("".join(str(r[k]) for k in ("k_raw", "v_raw", "k_tiles", "v_tiles", "scores", "probs+rescale"))))
    py = [sys.executable, "-B"]
    sh([*py, W / "codegen/assemble.py", W / OPS["fa"]["code"], d / "kernel.py"], d / "assemble.log")
    try:
        sh([*py, P / "hexagon-build/results/dev-fa-v3-20261210/scripts/gen1.py", d / "kernel.py", "fa_prefill", json.dumps(dict(S=s, H=h, KVH=kh)), json.dumps(par), d / "gen"], d / "gen.log", env=ENV, cwd=TL)
    except RuntimeError as e:
        return "v5 不接受这个排法：" + str(e).splitlines()[-1]
    link("fa", (s, h, kh), d / "gen/fa_prefill/generated.c", d)
    req = small / name / "in.request"
    (a, wa), (b, wb) = trace(small / name / "sim.elf", d, req, "generated"), trace(d / "sim.elf", d, req, "v5")
    same = (d / "generated.out").read_bytes() == (d / "v5.out").read_bytes()
    kinds = lambda j: {k: sum(x[0] == k for x in j) for k in ("dma", "matrix", "vector")}
    diff = next((f"第 {i} 个不同：生成 {x}，v5 {y}" for i, (x, y) in enumerate(zip(a, b)) if x != y), "" if len(a) == len(b) else "长度不同")
    each = {k: [x for x in a if x[0] == k] == [x for x in b if x[0] == k] for k in ("dma", "matrix", "vector")}
    return f"{'次数和顺序完全一致' if a == b else diff}；生成 {kinds(a)} 等待 {wa}，v5 {kinds(b)} 等待 {wb}；每个引擎内部顺序一致 {each}；输出{'逐位相同' if same else '不同'}"


if __name__ == "__main__":
    small, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    out.mkdir(parents=True)
    res = {}
    for n in ("fa-serial", "fa-shift", "fa-s256", "fa-s1024"):
        res[n] = one(n, small, out)
        print(f"{n}: {res[n]}", flush=True)
    (out / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
