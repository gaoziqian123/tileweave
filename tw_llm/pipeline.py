"""Translation of the LLM -> library -> solver -> kernel -> C -> small shapes on the simulator.  No phone.
usage: <python with TileLang> -B pipeline.py <fa | fa_nomask | fa_range | gemm> <dir with blocks.json and addresses.json> <new output dir> [--answered] [--load name] [--assume dir] [--shape S=2048,H=32,KVH=8 ...]
--shape: these real shapes instead of the ones of the operator (last option).
--load: for a loop with data as bounds, the load in the skeleton that the plan is chosen for.  --assume <dir>: blocks/<block>.py and assumed.json (prices) of that directory stand in
for blocks that are not in the library; for tests, such a plan is not a result.
Questions of the LLM stop the program as well; --answered: a human has read them and the records stand.
A block that is not in the library, or has no price for this hardware, stops the program: fill it, measure it alone (single/), add it (library.py measured), start again."""
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "outer"), str(HERE / "library"), str(HERE)]
import common as C
import to_solver as S
from check import check
from generate import find as plan_of, generate
from library import find, near, place
import test_small as T

OP, ANSWER, OUT = sys.argv[1], *(Path(x).resolve() for x in sys.argv[2:4])
O, BLOCKS = T.OPS[OP], ANSWER / "blocks.json"
opt = lambda n: sys.argv[sys.argv.index(n) + 1] if n in sys.argv else None
LOAD, ASSUME = opt("--load"), opt("--assume") and Path(opt("--assume")).resolve()
if ASSUME:
    C.assume(ASSUME / "assumed.json")
sk = C.parse(HERE / O["skeleton"])
SHAPES = [dict((k, int(v)) for k, v in (y.split("=") for y in x.split(","))) for x in sys.argv[sys.argv.index("--shape") + 1:]] if "--shape" in sys.argv else S.shapes(sk)


def stop(*lines):
    sys.exit("\n".join(["停止：", *lines]))


def look_up(info):
    """Code of every block that has any, from the library; the price must be there as well."""
    record, bad, log = {r["id"]: r for r in json.loads((ANSWER / "addresses.json").read_text())}, [], {}
    (OUT / "code").mkdir()
    for b in (b for b, r in info.items() if "call" in r):
        e = find(record[b]) if b in record else None
        stand_in = ASSUME and ASSUME / f"blocks/{b}.py"
        if b in record and e is None and stand_in and stand_in.exists():
            shutil.copy(stand_in, OUT / f"code/{b}.py")
            log[b] = dict(address="", source=f"NOT IN THE LIBRARY, stand-in {stand_in}", price="assumed")
        elif b not in record:
            bad.append(f"块 {b}：没有地址")
        elif e is None:
            s, d, diff = near(record[b])[0]
            bad.append(f"块 {b}：库里没有；最相近 {s} {d.name} {diff}")
        elif "unpriced" in e:
            bad.append(f"块 {b}：没有 {C.HARDWARE} 的单价")
        elif extra := {w["op"] for w in info[b]["work"]} - set(e["price"][C.HARDWARE]):
            bad.append(f"块 {b}：工作量用了 {sorted(extra)}，库里这份代码的单价是 {sorted(e['price'][C.HARDWARE])}")
        else:
            shutil.copy(place(record[b]) / "code.py", OUT / f"code/{b}.py")
            log[b] = dict(address=e["address"], source=e["source"], price=e["price"][C.HARDWARE])
    (OUT / "library.json").write_text(json.dumps(log, indent=1, ensure_ascii=False) + "\n")
    if bad:
        stop(*bad)
    return log


def large(s):
    """The plan for a real shape: kernel, C, object file.  Nothing is run."""
    d = OUT / "large" / "-".join(f"{k}{x}" for k, x in s.items())
    d.mkdir(parents=True)
    generate(HERE / O["skeleton"], BLOCKS, plan_of(OUT / "plan.json", s), OUT / "code", d / "kernel.py")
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
        if op == OP.split("_")[0] and (shape, tiles) not in seen:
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
    err, ask = check(sk, json.loads(BLOCKS.read_text()))
    if err or ask and "--answered" not in sys.argv:
        stop(*err, *(f"要问人：{q}" for q in ask))
    print("1 检查通过", flush=True)
    OUT.mkdir(parents=True)
    info = C.load(BLOCKS)
    for b, x in look_up(info).items():
        print(f"2 库里有 {b}：{x['source']} {x['price']}", flush=True)
    T.sh([sys.executable, "-B", HERE / "to_solver.py", BLOCKS, "--skeleton", HERE / O["skeleton"], "--out", OUT / "plan.json", *(["--load", LOAD] if LOAD else []), *(["--assume", ASSUME / "assumed.json"] if ASSUME else []), "--shape", *(",".join(f"{k}={v}" for k, v in s.items()) for s in SHAPES)], OUT / "solve.txt")
    print("3 求解\n" + (OUT / "solve.txt").read_text().rstrip(), flush=True)
    res, plans, shapes = {}, small_plans(info), SHAPES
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
