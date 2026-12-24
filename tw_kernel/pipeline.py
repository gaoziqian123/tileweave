"""Example file -> block records (records.py) -> code of the blocks (derived.py) -> solver -> kernel -> C -> small shapes on the simulator.  No phone.
usage: <python with TileLang> -B pipeline.py <fa_range | gemm> <new output dir> [--arch v79 | v81] [--small n] [--load name] [--shape S=960,H=32,KVH=8 ...]
--shape: these real shapes instead of the ones of the operator (last option).   --small: only the first n small shapes (0: none)
--load: for a loop with data as bounds, the load in the skeleton that the plan is chosen for."""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "outer"), str(HERE)]
import common as C
import to_solver as S
from check import check
from generate import find as plan_of, generate
import derived as DV
import records
import test_small as T

OP, OUT = sys.argv[1], Path(sys.argv[2]).resolve()
O, BLOCKS = T.OPS[OP], OUT / "blocks.json"
opt = lambda n: sys.argv[sys.argv.index(n) + 1] if n in sys.argv else None
LOAD, ARCH = opt("--load"), opt("--arch") or "v81"
EXAMPLE = HERE / O["skeleton"]
sk = C.parse(EXAMPLE)
SHAPES = [dict((k, int(v)) for k, v in (y.split("=") for y in x.split(","))) for x in sys.argv[sys.argv.index("--shape") + 1:]] if "--shape" in sys.argv else S.shapes(sk)


for _s in SHAPES:                                                  # the small shapes are only for right or wrong; these are the ones whose time counts
    DV.choice.check_shape(EXAMPLE, ARCH, _s)


def stop(*lines):
    sys.exit("\n".join(["停止：", *lines]))


def write_code():
    """the derived code of every vector block; library.json: where it comes from and the prices the solver uses"""
    prices, log = S.calibration(None, sk)[0], {}
    (OUT / "code").mkdir()
    info = C.load(BLOCKS)
    for b, x in DV.code(EXAMPLE, ARCH).items():
        (OUT / f"code/{b}.py").write_text(x["source"])
        log[b] = dict(source=f"derived from {x['equations']}, variant {x['variant']}, sha256 {x['sha256'][:16]}", price={w["op"]: prices[C.OPS[w["op"]][1]] for w in info[b]["work"]})
    (OUT / "library.json").write_text(json.dumps(log, indent=1, ensure_ascii=False) + "\n")
    return log


def large(s):
    """The plan for a real shape: kernel, C, object file.  Nothing is run."""
    d = OUT / "large" / "-".join(f"{k}{x}" for k, x in s.items())
    d.mkdir(parents=True)
    generate(EXAMPLE, BLOCKS, plan_of(OUT / "plan.json", s), OUT / "code", d / "kernel.py")
    T.sh([sys.executable, "-B", HERE / "outer/build.py", d / "kernel.py", d / "gen"], d / "gen.log", env=T.ENV, cwd=T.TL)
    T.sh([T.T / "hexagon-clang", *T.FLAGS, *O["flags"], "-DSELF_HVX_INLINE_PRIMITIVES", "-c", d / "gen/generated.c", "-o", d / "generated.o"], d / "cc.log")
    return "OK 已编译"


def small_plans(info):
    """1. order, delays and slots of every real plan with as many K/V (column) blocks as it has, but small ones;  2. plans of the solver for the small shapes of test_small.py,
    where the last blocks are short."""
    m, out, seen = S.Model(sk, info, LOAD), {}, set()
    (_, qn, Q), (_, kn, K) = sk.tiles
    for p in json.loads((OUT / "plan.json").read_text())["plans"]:
        s, t = p["shape"], p["tiles"]
        n = C.ceildiv(s[kn], t[K]) * 128 - (32 if s[kn] % t[K] else 0)
        s2 = {**s, kn: n, **(dict(K=128, M=77) if OP == "gemm" else dict(H=2 * s["H"] // s["KVH"], KVH=2))}
        t2 = {Q: 64 if qn != kn or s[qn] % t[Q] == 0 else 96, K: 128}
        if qn == kn and t[Q] >= s[qn]:
            t2[Q] = C.align_up(n, 32)
        out["plan-" + "-".join(map(str, s.values()))] = {**p, "shape": s2, "tiles": t2}
    c, _ = S.calibration(None, sk)
    for name, (op, shape, tiles, *_) in T.CASES.items():
        if op == OP and (shape, tiles) not in seen:
            seen.add((shape, tiles))
            s = dict(zip(sk.shape, shape))
            out["short-" + name] = {**m.show(m.top(c, s, [dict(zip((Q, K), tiles))])[0]), "shape": s}
    return out


def safe(f, *a, **k):
    try:
        return f(*a, **k)
    except (RuntimeError, SystemExit, subprocess.TimeoutExpired, OSError) as e:          # OSError: no Hexagon SDK tools (compile / simulator steps)
        return f"失败 {e}"


if __name__ == "__main__":
    data = records.records(EXAMPLE, ARCH)
    err, _ = check(sk, data)
    if err:
        stop(*err)
    print("1 块信息由例子推出，检查通过", flush=True)
    OUT.mkdir(parents=True)
    BLOCKS.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    info = C.load(BLOCKS)
    for b, x in write_code().items():
        print(f"2 代码 {b}：{x['source']} {x['price']}", flush=True)
    T.sh([sys.executable, "-B", HERE / "to_solver.py", BLOCKS, "--skeleton", EXAMPLE, "--out", OUT / "plan.json", *(["--load", LOAD] if LOAD else []),
          *(["--shape", *(",".join(f"{k}={v}" for k, v in s.items()) for s in SHAPES)] if "--shape" in sys.argv else [])], OUT / "solve.txt")
    print("3 求解\n" + (OUT / "solve.txt").read_text().rstrip(), flush=True)
    res, plans, shapes = {}, small_plans(info), SHAPES
    if opt("--small"):                                         # only the first n of the small shapes on the simulator
        plans = dict(list(plans.items())[:int(opt("--small"))])
    (OUT / "small").mkdir()
    with ThreadPoolExecutor(4) as ex:
        big = [ex.submit(safe, large, s) for s in shapes]
        few = {n: ex.submit(safe, T.one, n, OUT / "small", OP, p, BLOCKS, OUT / "code") for n, p in plans.items()}
        res["large"] = {str(s): f.result() for s, f in zip(shapes, big)}
        res["small"] = {n: f.result() for n, f in few.items()}
    for k, title in (("large", "4 真实形状"), ("small", "5 小形状")):
        for n, r in res[k].items():
            print(f"{title} {n} {({**plans[n]['shape'], **plans[n]['tiles']}) if k == 'small' else ''}：{r}")
    (OUT / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    good = all(r.startswith("OK") for r in res["large"].values()) and all(r.startswith("OK") and r.endswith("相同") for r in res["small"].values())
    print("全部通过" if good else "有失败")
    sys.exit(not good)
