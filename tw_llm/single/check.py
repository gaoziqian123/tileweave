"""One block alone: static rules, compile, small shapes on the simulator, FP64 reference, places that must not be written.   usage: see check.sh
The messages are written for the LLM that filled the block."""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
W, P = HERE.parent, HERE.parents[2]
sys.path[:0] = [str(HERE), str(W / "codegen")]
import assemble
from case import error as compiler_message
from programs import HEAD, TEST, TIME

# outside this repository (simulator and phone only): the calibration kit, TileLang with the Hexagon extension, the Hexagon tree, the SDK tools
RESULTS = Path(os.environ.get("TW_RESULTS", P / "hexagon-build/results"))
CALIB = RESULTS / "dev-hw-calib-20261215"
TL = Path(os.environ.get("TILELANG_ROOT", P / "tilelang"))
HX = Path(os.environ.get("HEXAGON_TREE", P / "hexagon"))
L = HX / "library/self"
T = Path(os.environ.get("HEXAGON_TOOLS_BIN") or f"{os.environ.get('HEXAGON_ENV', str(Path.home() / 'hexagon-env'))}/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/bin")
# flags of the phone package of fa_prefill, which needs NOQFP; all blocks belong to attention
FLAGS = (f"-mcpu=v81 -mv81 -mhvx=v81 -mhmx -mhvx-length=128B -fvectorize -G0 -fdata-sections -ffunction-sections -mllvm -enable-xqf-gen=true -O3 -fno-lto "
         f"-fno-strict-aliasing -ffp-contract=off -DSELF_HMX_SLOTS=32 -I{L} -I{L}/include -w").split()
NOQFP = ["-mllvm", "-disable-handle-qfp"]
SCATTER = ["-include", str(CALIB / "h3-measure/scripts/sw_scatter.h")]        # in software: the simulator has little VTCM
ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": f"{TL}:{TL}/3rdparty/tvm/python", "TVM_LIBRARY_PATH": f"{TL}/build/lib"}
LIMIT = 5e-4
f16, f32 = np.float16, np.float32
up = lambda a, m: -(-a // m) * m
assemble.spec = lambda name: json.loads((HERE / f"blocks/{name}.json").read_text())


# ---- shared with pack.py
def source(block, folder, text, out):
    """HEAD + code of the block + program -> one file; returns the messages of the static rules"""
    f = Path(folder) / f"{block}.py"
    if not f.exists():
        return [f"块 {block}：没有文件 {f.name}"]
    body = f.read_text().strip() + "\n"
    bad = [f"块 {block}：{e}" for e in assemble.check(block, body)]
    out.write_text(HEAD + body + text)
    out.with_suffix(".map.json").write_text(json.dumps([dict(block=block, first=HEAD.count("\n") + 1, lines=body.count("\n"))]))
    return bad


def generate(src, specs, params, out):
    """HexTile -> C; returns the message of the compiler or None"""
    r = subprocess.run(["nice", sys.executable, "-B", str(CALIB / "scripts/gen1.py"), str(src), "program", json.dumps(specs), json.dumps(params), str(out)], cwd=TL, capture_output=True, text=True, env=ENV)
    log = out.parent / f"{out.name}.log"
    log.write_text(r.stdout + r.stderr)
    return compiler_message(log, src.with_suffix(".map.json")) if r.returncode else None


# ---- tile format: tiles of 32 x 32 by rows, inside a tile two rows interleaved
def tiles(a):
    r, c = a.shape
    return a.reshape(r // 32, 32, c // 32, 32).transpose(0, 2, 1, 3).reshape(r // 32, c // 32, 16, 2, 32).swapaxes(3, 4).reshape(-1)


def untile(v, r, c):
    return v.reshape(r // 32, c // 32, 16, 32, 2).swapaxes(3, 4).reshape(r // 32, c // 32, 32, 32).transpose(0, 2, 1, 3).reshape(r, c)


DIAG = [r // 2 * 64 + 2 * r + r % 2 for r in range(32)]             # places of the diagonal inside a tile


def nmse(got, want):
    g, w = got.astype(np.float64), want.astype(np.float64)
    s = (w ** 2).sum()
    return float(((g - w) ** 2).sum() / s) if s else float((g ** 2).sum())


def span(index):
    index = np.unique(index)
    return f"{len(index)} 个，从第 {index[0]} 到第 {index[-1]}" if len(index) else "0 个"


def compare(name, got, want, rows, problems):
    """rows: row numbers of the two arrays"""
    got = got.reshape(len(rows), -1)
    want = want.reshape(len(rows), -1)
    if not np.isfinite(got).all():
        r, c = np.nonzero(~np.isfinite(got))
        problems.append(f"{name} 里有 NaN/Inf {len(r)} 个：行 {span(rows[r])}；列 {span(c)}")
        return 0.
    n = nmse(got, want)
    if n > LIMIT:
        g, w = got.astype(np.float64), want.astype(np.float64)
        r, c = np.nonzero(np.abs(g - w) > .05 * np.abs(w) + .01 * max(np.abs(w).mean(), 1e-9))
        problems.append(f"{name} 数值错误：NMSE {n:.2e}（要求 <= {LIMIT}）；明显不对的行 {span(rows[r])}" + (f"；列 {span(c)}" if got.shape[1] > 1 else "")
                        + (f"。例：第 {rows[r[0]]} 行" + (f"第 {c[0]} 列" if got.shape[1] > 1 else "") + f"得到 {g[r[0], c[0]]:.5g}，应为 {w[r[0], c[0]]:.5g}" if len(r) else ""))
    return n


# ---- softmax_nomask: every row block (rows M, size BR) gets N columns in pieces of BC.  In every piece after the first, the maximum grows in two rows of three
class Softmax:
    # a: six groups of 64 rows, so that every thread has work; the last one has 19 rows and room for 32
    CASES = {"a": dict(M=339, N=256, BR=352, BC=128), "b": dict(M=160, N=262, BR=128, BC=192), "c": dict(M=33, N=69, BR=64, BC=64)}
    NAMES = ["d", "scores", "probs", "rescale", "maxima", "sums", "scratch"]
    READ_ONLY = ("d", "scores")

    def __init__(s, c):
        g = np.random.default_rng(20261216)
        s.c, (M, N, BR, BC) = c, c.values()
        s.top = top = up(BR, 32)
        s.params, s.d = c, np.zeros(64, f32)
        s.calls, s.x = [], []
        for q in range(0, M, BR):
            rows, best = min(BR, M - q), None
            for k, kv in enumerate(range(0, N, BC)):
                cols = min(BC, N - kv)
                x = np.clip(g.standard_normal((top, BC)) * 2, -9, 9)
                x[:, cols:] = 11                                                # must not count
                grows = np.arange(top) % 3 != 2
                if best is not None:
                    x[:, :cols] = np.minimum(x[:, :cols], best[:, None] - .5)      # the maximum stays ...
                    at = np.where(np.arange(top) % 2, cols - 1, g.integers(0, cols, top))
                    x[grows, at[grows]] = best[grows] + g.uniform(.25, 3, grows.sum())      # ... or grows, in half of these rows in the last column
                x = x.astype(f16)
                best = x[:, :cols].max(1).astype(np.float64) if best is None else np.maximum(best, x[:, :cols].max(1))
                s.calls.append(dict(rows=rows, cols=cols, piece=k, slot=k % 2, grows=grows[:rows]))
                s.x.append(x)
        n2 = up(top, 64)
        resc = np.zeros((2, top // 32, 1024), f16)
        resc[:, :, DIAG] = .5
        s.start = [s.d, np.full((2, top, BC), 3, f16), np.full((2, top, BC), 7, f16), resc, np.full(n2, 5, f32), np.full(n2, 5, f32), np.full(6 * 4 * up(BC, 128), np.nan, f16)]
        now, s.sent = s.start[1].reshape(2, -1).copy(), []
        for c, x in zip(s.calls, s.x):
            now[c["slot"]] = tiles(x)
            s.sent.append(now.copy())

    def before(s, i):
        return 1, s.sent[i]

    def shape(s):
        return f"总行数 {s.c['M']}，总列数 {s.c['N']}，满块 {s.c['BR']} 行 × BC={s.c['BC']} 列"

    def call(s, i):
        c = s.calls[i]
        return f"rows={c['rows']}，kv_rows={c['cols']}，BC={s.c['BC']}，同一批行的第 {c['piece'] + 1} 段"

    def judge(s, i, old, new, bad):
        c, top, BC = s.calls[i], s.top, s.c["BC"]
        rows, cols = c["rows"], c["cols"]
        x = s.x[i][:rows, :cols].astype(np.float64)
        if c["piece"] == 0:
            s.m, s.l = np.full(rows, -1e4), np.zeros(rows)
        m = np.maximum(s.m, x.max(1))
        p = np.zeros((rows, BC))
        p[:, :cols] = 2. ** (x - m[:, None])
        f = 2. ** (s.m - m)
        s.m, s.l = m, s.l * f + p.sum(1)
        probs, resc = new[2].reshape(2, -1), new[3].reshape(2, top // 32, 1024)
        diag = resc[c["slot"]][:, DIAG].reshape(-1)
        got = dict(probs=untile(probs[c["slot"]], top, BC), maxima=new[4], sums=new[5], rescale=diag)
        if not (np.array_equal(probs[1 - c["slot"]], old[2].reshape(2, -1)[1 - c["slot"]]) and np.array_equal(resc[1 - c["slot"]], old[3].reshape(resc.shape)[1 - c["slot"]])):
            bad.append("改写了这次没有传入的 probs 或 rescale 缓冲（越界）")
        off = resc.copy()
        off[:, :, DIAG] = 0
        if off.any():
            bad.append(f"rescale 的非对角元素被写成了非 0，{int((off != 0).sum())} 个；只能写对角线")
        for n, v in got.items():
            if not np.isfinite(v[rows:]).all():
                bad.append(f"{n} 的填充行（第 {rows} 行起）里有 NaN/Inf")
        if cols < BC and np.any(got["probs"][:rows, cols:]):
            r, k = np.nonzero(got["probs"][:rows, cols:])
            bad.append(f"kv_rows={cols} 之后的列，probs 必须是 0：行 {span(r)}；列 {span(k + cols)}")
        n = []
        parts = [("", np.arange(rows))] if c["piece"] == 0 else [("（最大值变大的行）", np.flatnonzero(c["grows"])), ("（最大值不变的行）", np.flatnonzero(~c["grows"]))]
        for label, r in parts:
            for name, want in (("probs", p[:, :cols]), ("maxima", m), ("sums", s.l), ("rescale 对角元素", f)):
                n.append(compare(name + label, got[name.split()[0]][r][:, :cols] if name == "probs" else got[name.split()[0]][r], want[r], r, bad))
        return max(n)


# ---- find_range: one call per row block, every call with another mask
class FindRange:
    CASES = {"a": dict(M=32 * 12 - 13, S=200, BR=32), "b": dict(M=64 * 12 - 50, S=256, BR=64), "c": dict(M=5 * 12, S=60, BR=5)}
    NAMES = ["d", "mask_rows", "kv_range"]
    READ_ONLY = ("d", "mask_rows")
    KINDS = ["每一列都有用", "左边的列有用", "一列都没有用", "右边的列有用", "中间的列有用", "只有一个元素有用，在最后一行的最后一列", "只有一个元素有用，在第一行的第一列", "两头有用，中间没用", "零散的几个元素有用",
             "有几行整行被遮住", "有用的元素都是 -15.99，其余是 -16", "一列都没有用"]

    def __init__(s, c):
        g = np.random.default_rng(20261217)
        s.c, (M, S, BR) = c, c.values()
        s.params, s.d, s.width, s.calls, s.x = c, np.zeros(64, f32), up(S, 64), [], []
        for k, q in enumerate(range(0, M, BR)):
            rows, open_ = min(BR, M - q), np.zeros((min(BR, M - q), S), bool)
            i, j = np.arange(rows)[:, None], np.arange(S)[None]
            p = [j >= 0, j <= S // 3 + i, j < 0, j >= S // 2 + 1 + i % 3, (j > S // 3) & (j < S // 2), (j == S - 1) & (i == rows - 1), (j == 0) & (i == 0), (j < 3) | (j > S - 5), g.random((rows, S)) < 2 / S / rows,
                 (j <= S // 2) & (i % 3 == 1), (j > S // 5) & (j < S // 4 + 1), j < 0][k]
            open_ |= p
            x = np.zeros((BR, s.width), f16)                              # rows and columns that do not count look open ...
            x[:, S + (s.width - S) // 2:] = np.nan                         # ... or are NaN
            shut = -16. if k == 10 else np.where(g.random((rows, S)) < .5, -65504., -np.inf)
            x[:rows, :S] = np.where(open_, -15.99 if k == 10 else g.choice([0., -3.5], (rows, S)), shut)
            at = np.flatnonzero(open_.any(0))
            s.calls.append(dict(rows=rows, kind=s.KINDS[k], lo=int(at[0]) if len(at) else 0, hi=int(at[-1]) + 1 if len(at) else 0))
            s.x.append(x)
        s.start = [s.d, np.full((BR, s.width), 1, f16), np.full(32, 77777, np.int32)]

    def before(s, i):
        return 1, s.x[i]

    def shape(s):
        return f"S={s.c['S']} 列，满块 BR={s.c['BR']} 行"

    def call(s, i):
        return f"rows={s.calls[i]['rows']}，S={s.c['S']}，mask：{s.calls[i]['kind']}"

    def judge(s, i, old, new, bad):
        c, (lo, hi), S = s.calls[i], (int(v) for v in new[2][:2]), s.c["S"]
        if not np.array_equal(new[2][2:], old[2][2:]):
            bad.append("改写了 kv_range 第 2 个以后的元素")
        if c["hi"] == 0:
            if (lo, hi) != (0, 0):
                bad.append(f"每一列都被遮住，应写 0, 0，写的是 {lo}, {hi}")
            return 0.
        if not 0 <= lo <= c["lo"] or not c["hi"] <= hi <= S:
            bad.append(f"范围不对：写的是 [{lo}, {hi})；有用的列从 {c['lo']} 到 {c['hi'] - 1}，范围要包住它们，而且在 0 到 {S} 之间")
        elif lo // 64 != c["lo"] // 64 or up(hi, 64) != up(c["hi"], 64):
            bad.append(f"范围太宽：写的是 [{lo}, {hi})，有用的列从 {c['lo']} 到 {c['hi'] - 1}；按 64 列一组取整后不应多出整组")
        return 0.


# ---- norm_out
class NormOut:
    CASES = {"a": dict(M=83, N=128, BR=64, cols=128), "b": dict(M=37, N=160, BR=64, cols=96), "c": dict(M=34, N=32, BR=33, cols=32)}
    NAMES = ["output", "acc", "sums"]
    READ_ONLY = ("acc", "sums")

    def __init__(s, c):
        g = np.random.default_rng(20261216)
        s.c, (M, N, BR, cols) = c, c.values()
        s.top = top = up(BR, 32)
        s.params, s.calls, s.x = c, [], []
        s.sums = np.exp2(g.uniform(0, 12, up(top, 64))).astype(f32)
        s.sums[min(BR, M):] = 0
        for q in range(0, M, BR):
            rows = min(BR, M - q)
            x = (g.standard_normal((top, cols)) * 4).astype(f16)
            x[rows:] = np.nan
            s.calls.append(dict(rows=rows, first=q))
            s.x.append(x)
        s.start = [np.full((M, N), -7.25, f32), np.full((top, cols), np.nan, f16), s.sums]

    def before(s, i):
        return 1, tiles(s.x[i])

    def shape(s):
        return f"output {s.c['M']} 行 × {s.c['N']} 列，满块 {s.c['BR']} 行，cols={s.c['cols']}"

    def call(s, i):
        return f"first_row={s.calls[i]['first']}，rows={s.calls[i]['rows']}，cols={s.c['cols']}"

    def judge(s, i, old, new, bad):
        q, rows, cols = s.calls[i]["first"], s.calls[i]["rows"], s.c["cols"]
        y, before = new[0].reshape(s.c["M"], -1), old[0].reshape(s.c["M"], -1)
        other = y != before
        other[q:q + rows, :cols] = False
        if other.any():
            r, k = np.nonzero(other)
            bad.append(f"写到了 output 中不属于这一段的位置：行 {span(r)}；列 {span(k)}")
        want = s.x[i][:rows].astype(np.float64) / s.sums[:rows, None].astype(np.float64)
        got, r = y[q:q + rows, :cols], np.arange(rows)
        n, k = compare("output（行号从 first_row 数起）", got, want, r, bad), len(bad)
        if np.isfinite(got).all() and n <= LIMIT:                # every row counts the same, also the ones with large sums
            n = max(n, compare("output 每行乘回 sums 之后（行号从 first_row 数起）", got * s.sums[:rows, None], want * s.sums[:rows, None], r, bad))
        return n


KIND = {"find_range": FindRange, "softmax_nomask": Softmax, "norm_out": NormOut}


def run(cmd, log, **k):
    with open(log, "w") as f:
        return subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, **k).returncode


def one(block, case, src, d):
    """(passed, message) of one shape"""
    t = KIND[block](dict(KIND[block].CASES[case]))
    where = f"块 {block}，测试形状 {case}（{t.shape()}）"
    d.mkdir()
    specs = {"d": dict(shape=list(t.start[0].shape), dtype="float32")}
    e = generate(src, specs, t.params, d / "gen")
    if e:
        return False, f"块 {block}，HexTile 编译失败：\n{e}"
    data = np.array([len(t.start), len(t.calls)] + [a.nbytes for a in t.start], np.uint32).tobytes() + b"".join(a.tobytes() for a in t.start)
    for i in range(len(t.calls)):
        k, x = t.before(i)
        data += np.array([k, x.nbytes], np.uint32).tobytes() + x.tobytes()
    (d / "in.bin").write_bytes(data)
    cc = [T / "hexagon-clang", *FLAGS, *NOQFP, *SCATTER]
    if run([*cc, "-DSELF_HVX_INLINE_PRIMITIVES", f'-DGEN_C="{d}/gen/generated.c"', "-DDTYPE=SELF_F32", "-c", HERE / "harness.c", "-o", d / "k.o"], d / "cc.log") or \
       run([*cc, "-c", L / "hvx/reorder/f16.c", "-o", d / "f.o"], d / "cc2.log") or \
       run([T / "hexagon-clang", "-mv81", d / "k.o", d / "f.o", "-o", d / "sim.elf", "-Wl,--gc-sections", "-lm", "-lhexagon"], d / "ld.log"):
        return False, f"{where}：生成的 C 编译失败：{[l for n in ('cc.log', 'cc2.log', 'ld.log') if (d / n).exists() for l in (d / n).read_text().splitlines() if 'error' in l][:3]}"
    try:
        run(["nice", T / "hexagon-sim", "--mv81", "--quiet", d / "sim.elf", "--", d / "in.bin", d / "out.bin"], d / "sim.log", timeout=100)
    except subprocess.TimeoutExpired:
        return False, f"{where}：运行超过 100 秒，可能是死循环"
    log = (d / "sim.log").read_text()
    if "status 0 " not in log:
        return False, f"{where}：运行出错（访问了非法地址、区域超出缓冲或参数不合法），停在第 {log.count('CALL ') + 1} 次调用（{t.call(min(log.count('CALL '), len(t.calls) - 1))}）：{' / '.join(log.splitlines()[-2:])[-300:]}"
    out, size = (d / "out.bin").read_bytes(), [a.nbytes for a in t.start]
    at, old, worst, cycles, msgs = 0, [a.reshape(-1) for a in t.start], 0., [], []
    for i, line in enumerate(l.split() for l in log.splitlines() if l.startswith("CALL ")):
        bad = []
        new = []
        for a in t.start:
            new.append(np.frombuffer(out, a.dtype, a.size, at))
            at += a.nbytes
        k, x = t.before(i)
        old[k] = x.reshape(-1)
        if int(line[7]):
            bad.append(f"写到了缓冲 {t.NAMES[int(line[9])]} 之外的内存（越界）")
        if int(line[3]):
            bad.append(f"两个线程写了同一处内存，在缓冲 {t.NAMES[int(line[5])]} 里，{line[3]} 处。检查线程分工" + ("，以及 scratch 的第一维是否用了 tid" if t.NAMES[int(line[5])] == "scratch" else ""))
        bad += [f"改写了只读的缓冲 {n}" for n, a, b in zip(t.NAMES, old, new) if n in t.READ_ONLY and a.tobytes() != b.tobytes()]
        worst = max(worst, t.judge(i, old, new, bad))
        cycles.append(line[11])
        old = new
        if bad:
            msgs.append(f"{where}，第 {i + 1} 次调用（{t.call(i)}）：\n  - " + "\n  - ".join(bad[:4]))
    if len(cycles) != len(t.calls):
        return False, f"{where}：测试台出错，调用次数不对"
    if len(msgs) > 1:
        msgs[0] += f"\n  （这个形状的 {len(t.calls)} 次调用里有 {len(msgs)} 次不对，只列第一次）"
    return not msgs, msgs[0] if msgs else f"OK 形状 {case}（{t.shape()}）NMSE 最大 {worst:.1e}；最慢线程的模拟器周期，按调用 {' '.join(cycles)}（只能用来比较写法，不是手机时间）"


def check(folder, block, out):
    out.mkdir(parents=True)
    bad = source(block, folder, TEST[block], out / "kernel.py")
    if bad:
        return False, bad
    with ThreadPoolExecutor(3) as ex:
        res = list(ex.map(lambda c: one(block, c, out / "kernel.py", out / c), KIND[block].CASES))
    return all(ok for ok, _ in res), list(dict.fromkeys(m for _, m in sorted(res, key=lambda r: not r[0])))


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[2] not in KIND or Path(sys.argv[3]).exists():
        sys.exit(f"usage: check.sh <dir with <block>.py> <block: {' | '.join(KIND)}> <new output dir>")
    t0 = time.time()
    ok, lines = check(Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3]).resolve())
    print("\n".join(lines) + ("\nPASS" if ok else "\nFAIL"))
    (Path(sys.argv[3]) / "result.json").write_text(json.dumps(dict(block=sys.argv[2], ok=ok, seconds=round(time.time() - t0, 1), messages=lines), ensure_ascii=False, indent=1) + "\n")
    sys.exit(not ok)
