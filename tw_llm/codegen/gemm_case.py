"""GEMM counterpart of case.py.   python gemm_case.py gen <case> <blocks> <out dir> [<block>]  |  make <case> <file.request>  |  judge <case> <file.request> <file.output>
Reference: FP64 X W^T.  Rule: NMSE <= 5e-4 (ggml), no NaN / Inf, inputs unchanged.  The cases also cover the three kinds of plans that the solver gave."""
import json
import os
import sys
from pathlib import Path
import numpy as np

P = Path(__file__).resolve().parents[3]
LIMIT, TL = 5e-4, Path(os.environ.get("TILELANG_ROOT", P / "tilelang"))
RESULTS = Path(os.environ.get("TW_RESULTS", P / "hexagon-build/results"))
HX = Path(os.environ.get("HEXAGON_TREE", P / "hexagon"))
# a: last token block odd, last column block short, store before multiply;  b: full blocks of 128 columns, two token blocks;  c: one short column block, fewer blocks than delays
CASES = {"a": ((77, 224, 128), dict(tiles=dict(BR=64, BC=96), seq=[0, 1, 3, 2], lags=[0, 0, 0, 2], slots=[2, 2])),
         "b": ((128, 512, 256), dict(tiles=dict(BR=64, BC=128), seq=[0, 1, 2, 3], lags=[0, 0, 0, 1], slots=[2, 2])),
         "c": ((33, 96, 96), dict(tiles=dict(BR=64, BC=128), seq=[0, 1, 2, 3], lags=[0, 0, 1, 2], slots=[2, 2]))}


def compile_kernel(kernel, shape, out, **params):
    """DSL -> C, with the same checks as the hand-written kernel (on-chip bytes <= 8 MiB, no lowering rule switched off)."""
    sys.path[:0] = [str(TL), str(TL / "3rdparty/tvm/python"), str(RESULTS / "dev-gemm-prefill-v2-20261210/scripts")]
    import sweep_gen as S
    op, (m, n, k) = "gemm_prefill_packed", shape
    kern, src = S.kernel_at(op, kernel)
    return S.compile_one(kern, src, op, S.gemm_specs(op, m, n, k), dict(M=m, N=n, K=k, workers=6, **params), Path(out))


def make(name):
    sys.path.insert(0, str(HX / "probes/gemm-packed/tools"))
    from pack_ref import pack_b32
    (m, n, k), g = CASES[name][0], np.random.default_rng(20261215)
    x, w = g.standard_normal((m, k)).astype(np.float16), g.standard_normal((n, k)).astype(np.float16)
    head, data = [7, 3, 0, 0, 0, 0], b""
    for i, a in enumerate((x, pack_b32(w).reshape(n, k), np.full((m, n), np.nan, np.float32))):
        head += [len(data), a.nbytes, int(i == 2)]
        data += a.tobytes() + b"\xa5" * (-a.nbytes % 4096 + 4096)      # a guard page after every tensor
    head[2] = len(data)
    return x, w, np.array(head, np.uint32).tobytes(), data


def judge(name, request, output):
    x, w, head, data = make(name)
    at, size, _ = np.frombuffer(head, np.uint32)[-3:]
    got = Path(output).read_bytes()
    if got[:at] != data[:at] or got[at + size:] != data[at + size:]:
        return "输出张量之外的内存被改写了"
    want = x.astype(np.float64) @ w.astype(np.float64).T
    y = np.frombuffer(got, np.float32, want.size, at).reshape(want.shape).astype(np.float64)
    ok = np.isfinite(y)
    d = np.where(ok, y, 0) - want
    e = (d ** 2).sum() / (want ** 2).sum()
    if ok.all() and e <= LIMIT:
        return f"OK NMSE {e:.2e}"
    wrong = ~ok | (np.abs(d) > 0.1 * np.sqrt((want ** 2).mean()))
    r, c = np.flatnonzero(wrong.any(1)), np.flatnonzero(wrong.any(0))
    (m, n, k), t = CASES[name][0], CASES[name][1]["tiles"]
    span = lambda v: f"{len(v)} 个，从第 {v[0]} 到第 {v[-1]}" if len(v) else "0 个"
    return (f"数值错误：NMSE {e:.2e}（要求 <= {LIMIT}），NaN/Inf {int((~ok).sum())} 个；明显不对的 token {span(r)}，输出列 {span(c)}。"
            f"测试形状：{m} 个 token，{n} 个输出列，内积长度 {k}，token 段 {t['BR']}，输出列段 {t['BC']}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "gen":
        from gemm_outer import assemble
        out = Path(a[3])
        bad = assemble(a[2], CASES[a[1]][1], out / "kernel.py", a[4] if len(a) > 4 else None)
        if bad:
            print("\n".join(bad))
            sys.exit(3)
        print(compile_kernel(out / "kernel.py", CASES[a[1]][0], out / "gen"))
    elif a[0] == "make":
        _, _, head, data = make(a[1])
        Path(a[2]).write_bytes(head + data)
    else:
        r = judge(*a[1:])
        print(r)
        sys.exit(not r.startswith("OK"))
