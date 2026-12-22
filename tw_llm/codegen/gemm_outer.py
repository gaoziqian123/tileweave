"""GEMM: write the outer code from one plan of to_solver.py and put the two block bodies in front of it -> one complete kernel.
usage: python gemm_outer.py <dir with layout_x.py, store_y.py> <plan.json> <M,N,K> <rank 1..3> <out kernel.py> [--only <block>]
Exit 1: a block file breaks the rules of fill_prompt.md; the message names the block and can be sent back as it is."""
import json
import sys
from pathlib import Path
from assemble import HAND, check

NAMES = ["layout_x", "store_y"]
ITEMS = ["fetch_w", "layout_x", "multiply", "store_y"]          # item numbers in seq / lags, the order of STEPS in steps/schedules/gemm_prefill_packed.py
HEAD = '''"""GEMM prefill with a pre-packed weight: FP16 X[M, K], Wp[N, K] (B32) -> FP32 Y[M, N].  Written by gemm_outer.py; plan: {plan}"""
from __future__ import annotations

from tilelang.hexagon import language as H

ROW = H.layout.row_major()
A32 = H.layout.tile32(zip=2, tile_order="row")
B32 = H.layout.tile32(zip=2, tile_order="row", inner_transpose=True)


'''
OUTER = '''@H.prim_func
def gemm_prefill_packed(X: H.Tensor, Wp: H.Tensor, Y: H.Tensor, M=960, N=4096, K=4096, BR={BR}, BC={BC}, workers=6):
    H.annotate_layout({{X: ROW, Wp: B32, Y: ROW}})
    pair_buf = H.alloc_vtcm((workers, 2, 2, K), "float16")
    x_tiles = H.alloc_vtcm((BR, K), "float16")
    w_tiles = H.alloc_vtcm(({W}, BC, K), "float16")
    acc = H.alloc_vtcm(({A}, BR, BC), "float16")
    H.annotate_layout({{pair_buf: ROW, x_tiles: A32, w_tiles: B32, acc: A32}})
    fetched = H.alloc_ticket_array({T}, engine="dma")
    product = H.alloc_ticket_array({T}, engine="hmx")
    chunks = H.ceildiv(N, BC)
    for first_row in H.serial(0, M, BR):
        rows = H.min(BR, M - first_row)
        # step i runs item x on column block i - lag(x)
        for i in H.serial(0, chunks + {last}):
{body}
    H.drain()
'''


def outer(p):
    """Every wait is derived from the plan: wait for a job unless an earlier item has already waited for it."""
    lag, at, (W, A) = p["lags"], {x: k for k, x in enumerate(p["seq"])}, p["slots"]
    f, l, m, s = range(4)
    done = lambda a, b, d: (lag[a] - d, at[a]) < (lag[b], at[b])          # item a on block j - d has finished its turn before item b on block j
    # what the schedule itself must guarantee; everything else is a wait on a queue
    for ok, text in ((done(f, m, 0), "fetch before multiply"), (done(m, s, 0), "multiply before store"), (done(l, m, 0) and lag[l] == 0, "layout before multiply"),
                     (done(m, f, W), "w slot is refilled before its last reader was submitted"), (done(s, m, A), "acc slot is refilled before it was stored")):
        if not ok:
            raise SystemExit(f"plan not executable: {text}")
    T = max(W, A, max(lag) + 1)
    out = []
    for x in p["seq"]:
        j = f"i - {lag[x]}" if lag[x] else "i"
        if x == l:
            out += ["if i == 0:", "    H.work_run(layout_x, workers, X, pair_buf, x_tiles, first_row, rows, K, A32)"]
            continue
        n = ITEMS[x][0]
        out += [f"if i >= {lag[x]} and {j} < chunks:" if lag[x] else "if i < chunks:", f"    {n}j = {j}", f"    {n}col = {n}j * BC", f"    {n}cols = H.min(BC, N - {n}col)"]
        if x == f:
            if not done(s, f, W):                                           # store_y of block j - W has not waited for the product yet
                out += [f"    if fj >= {W}:", f"        H.wait_hmx(product[(fj - {W}) % {T}])"]
            out += [f"    fetched[fj % {T}] = H.dma_submit(dst=w_tiles[fj % {W}, :fcols, :], src=Wp[fcol:fcol + fcols, :K], src_offset=fcol * K * 2, dst_offset=(fj % {W}) * BC * K * 2,",
                    "                                    row_elements=K, rows=fcols, src_stride=K * 2, dst_stride=K * 2)"]
        elif x == m:
            out += [f"    H.wait_dma(fetched[mj % {T}])",
                    f"    product[mj % {T}] = H.hmx_submit(dst=acc[mj % {A}, :, :], lhs=x_tiles, rhs=w_tiles[mj % {W}, :, :], transpose_rhs=True, scale=1.0, valid_m=rows, valid_n=mcols, valid_k=K)"]
        else:
            out += [f"    H.wait_hmx(product[sj % {T}])", f"    H.work_run(store_y, workers, acc, Y, sj % {A}, first_row, scol, rows, scols)"]
    return OUTER.format(BR=-(-p["tiles"]["BR"] // 32) * 32, BC=p["tiles"]["BC"], W=W, A=A, T=T, last=max(lag), body="\n".join(" " * 12 + o for o in out))


def assemble(folder, plan, out, only=None):
    text, where, bad = HEAD.format(plan=json.dumps({k: plan[k] for k in ("tiles", "seq", "lags", "slots")})), [], []
    for n in NAMES:
        f = (Path(folder) if only in (None, n) else HAND) / f"{n}.py"
        if not f.exists():
            bad.append(f"块 {n}：没有文件 {f.name}")
            continue
        body = f.read_text().strip() + "\n"
        bad += [f"块 {n}：{e}" for e in check(n, body)]
        where.append(dict(block=n, first=text.count("\n") + 1, lines=body.count("\n")))
        text += body + "\n\n"
    if not bad:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text + outer(plan))
        Path(out).with_suffix(".map.json").write_text(json.dumps(where))
    return bad


def plans(path, shape):
    """The three best plans of one shape."""
    shape = list(shape)
    return next(p["top3"] for p in json.loads(Path(path).read_text())["plans"] if list(p["shape"].values()) == shape)


if __name__ == "__main__":
    a = sys.argv[1:]
    only = a[a.index("--only") + 1] if "--only" in a else None
    if only not in (None, *NAMES):
        sys.exit(f"没有块 {only}，可选 {NAMES}")
    bad = assemble(a[0], plans(a[1], map(int, a[2].split(",")))[int(a[3]) - 1], a[4], only)
    print("\n".join(bad) if bad else f"OK {a[4]}")
    sys.exit(bool(bad))
