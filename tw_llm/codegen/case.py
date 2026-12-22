"""Inputs, reference and verdict of one small test case.   python case.py make <case> <file.request>  |  case.py judge <case> <file.request> <file.output>  |  case.py error <log> <map.json>
Reference: FP64 attention by definition.  Rule: NMSE <= 5e-4 (ggml), no NaN / Inf, inputs unchanged."""
import json
import math
import re
import sys
from pathlib import Path
import numpy as np

D, LIMIT = 128, 5e-4
# a: short last query block and short last K/V block, 2 heads per group;  b: only full K/V blocks (the strip form of layout_k), 4 heads per group, finite mask values, large scores
CASES = {"a": dict(S=200, H=4, KVH=2, par=dict(BR=96, BC=128, kn=0)), "b": dict(S=128, H=8, KVH=2, par=dict(BR=96, BC=64, kn=1))}
SCHED = dict(order=3, store=1, sloop=2, sseq=1253647, slag=121213, slots=222212)


INF, LOW = -np.inf, -65504.


def masks(S, g):
    """Masks by name.  Open places hold finite values above -16; everything else counts as minus infinity (also -65504 and, by the rule of softmax, anything <= -16)."""
    i, j = np.arange(S)[:, None], np.arange(S)[None]
    some, shut = g.uniform(-4, 0, (S, S)), lambda on, v=INF: np.where(on, 0., v)
    a, n = max(1, S // 5) + 3, S // 3 + 1
    sparse = g.random((S, S)) < 3 / S
    hole = (j < 7) | (abs(i - j) < 9)                                # the first columns and a band: closed blocks in the middle of the range
    late = (j <= i) & (i >= S // 2)
    return {"finite": some, "zero": np.zeros((S, S)), "causal": shut(j <= i), "causal_low": shut(j <= i, LOW), "causal_16": np.where(j <= i, some, -16.), "window": shut((j <= i) & (j > i - a)),
            "window_both": shut(abs(i - j) < a), "blocks": shut(i // n == j // n), "anti": shut(j >= i), "sparse": np.where(sparse, some, INF), "hole": shut(hole), "late": shut(late),
            "one_column": shut((j == S - 1) & (i >= 0)), "rows_closed": shut((j <= i) & (i % 5 != 2)), "all_closed": np.full((S, S), INF)}


def make(name):
    c, g = CASES[name], np.random.default_rng(20261215)              # nomask: no mask tensor, no causal mask, larger scores;  mask: a name of masks()
    q, k, v = (g.standard_normal((n, c["S"], D)) for n in (c["H"], c["KVH"], c["KVH"]))
    m = np.zeros((c["S"],) * 2)
    if name == "b":
        q, m = q * 3, g.uniform(-4, 0, m.shape)
    m[np.triu_indices(c["S"], 1)] = -np.inf
    if c.get("mask"):
        m = masks(c["S"], g)[c["mask"]]
    x = [a.astype(np.float16) for a in ((q * 3, k, v) if c.get("nomask") else (q, k, v, m))] + [np.full(q.shape, np.nan, np.float32)]
    head, data = [0, len(x), 0, 0, 0, 0], b""
    for i, a in enumerate(x):
        head += [len(data), a.nbytes, int(i == len(x) - 1)]
        data += a.tobytes() + bytes(-a.nbytes % 4096)
    head[2] = len(data)
    return x, np.array(head, np.uint32).tobytes(), data


def judge(name, request, output):
    x, _, data = make(name)
    got = Path(output).read_bytes()
    size = x[-1].nbytes
    at = len(data) - size - (-size % 4096)
    if got[:at] != data[:at]:
        return "输入张量被改写了：某个块写到了自己的输出之外"
    q, k, v, m = (a.astype(np.float64) for a in (x[:4] if len(x) == 5 else [*x[:3], np.zeros(1)]))
    closed = None
    if CASES[name].get("mask"):                                      # the rule of softmax; a row without any open place has no defined result, 0 is asked for here
        m = np.where(m <= -16, -np.inf, m)
        closed = np.isinf(m).all(-1)
        m[closed] = 0
    s = np.einsum("htd,hsd->hts", q, k.repeat(len(q) // len(k), 0)) / math.sqrt(D) + m
    p = np.exp(s - s.max(-1, keepdims=True))
    want = p / p.sum(-1, keepdims=True) @ v.repeat(len(q) // len(k), 0)
    if closed is not None:
        want[:, closed] = 0
    y = np.frombuffer(got, np.float32, x[-1].size, at).reshape(want.shape).astype(np.float64)
    ok = np.isfinite(y)
    size = lambda x: np.where(x > 0, x, 1)
    e = ((np.where(ok, y, 0) - want) ** 2).sum((0, 2)) / size((want ** 2).sum((0, 2)))
    n = float(((np.where(ok, y, 0) - want) ** 2).sum() / size((want ** 2).sum()))
    if ok.all() and n <= LIMIT:
        return f"OK NMSE {n:.2e}"
    bad = np.flatnonzero((e > LIMIT) | ~ok.all((0, 2)))
    heads = np.flatnonzero([(not o.all()) or ((np.where(o, a, 0) - w) ** 2).sum() > LIMIT * (w ** 2).sum() for a, w, o in zip(y, want, ok)])
    c = CASES[name]
    return (f"数值错误：NMSE {n:.2e}（要求 <= {LIMIT}），NaN/Inf {int((~ok).sum())} 个；{len(bad)} / {c['S']} 个 token 不对，从第 {bad[0] if len(bad) else '-'} 个到第 {bad[-1] if len(bad) else '-'} 个；"
            f"不对的 query head {heads.tolist()}。测试形状：{c['S']} 个 token，{c['H']} 个 query head，{c['KVH']} 个 K/V head，query 段 {c['par']['BR']}，K/V 段 {c['par']['BC']}")


def error(log, table):
    """Last compiler message, with the line of the assembled kernel turned into a line of the block file."""
    t = Path(log).read_text()
    where = json.loads(Path(table).read_text())

    def line(m):
        for w in where:
            if w["first"] <= int(m[1]) < w["first"] + w["lines"]:
                return f"块 {w['block']} 第 {int(m[1]) - w['first'] + 1} 行"
        return m[0]
    last = [l for l in t.splitlines() if l.strip()][-6:]
    last = last[next((i for i, l in enumerate(last) if re.match(r"\S*(Error|Exception)\b", l)), -1):]
    return re.sub(r"(?:/\S*kernel\.py:|\bline )(\d+)(?::\d+)?", line, "\n".join(last))[-1200:]


def cycles(log, symbols, hand):
    """Simulator cycles of every worker function, next to the hand-written ones: finds slow fallbacks of the compiler, not a time on the phone."""
    last = {m[1]: int(m[2]) for m in re.finditer(r"^C (\w+) (\d+)$", Path(log).read_text(), re.M)}
    name = {f"{int(l.split()[0], 16):x}": l.split()[-1] for l in Path(symbols).read_text().splitlines() if l.endswith("_callback")}
    out = {}
    for k, v in last.items():
        f = re.sub(r"_\d+_callback$", "", name[k])
        out[f] = out.get(f, 0) + v
    ref = json.loads(Path(hand).read_text())
    return "模拟器周期 / 手写：" + "，".join(f"{f} {v / ref[f]:.2f}" for f, v in sorted(out.items()) if f != "prepare_k")      # prepare_k: its scatter runs in software here


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "make":
        _, head, data = make(a[1])
        Path(a[2]).write_bytes(head + data)
    elif a[0] == "params":
        c = CASES[a[1]]
        print(json.dumps({k: c[k] for k in ("S", "H", "KVH")} | dict(D=D)), json.dumps(SCHED | c["par"]), c["S"], c["H"], c["KVH"], sep="\n")
    elif a[0] == "judge":
        r = judge(*a[1:])
        print(r)
        sys.exit(not r.startswith("OK"))
    elif a[0] == "cycles":
        print(cycles(*a[1:]))
    else:
        print(error(*a[1:]))
