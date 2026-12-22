"""Row-stream outer form (2026-12-22 qwen35-ops-a): a standalone kernel around ONE derived row block (tw_gen problems.P entry rendered by gen.render).
No operator name, shape or block name is special here: everything comes from the problem dict (tensors, signature, axes) and the plan.

Serial meaning:  for every chunk c of `chunk` rows of the call:  in_c = fetch(inputs[c]);  out_c = block(in_c, shared);  store(out_c)
  streamed tensors  = row tensors whose index is ("i",): one row per row of the call, moved by DMA between DDR and a per-worker VTCM slot
  shared tensors    = row tensors whose index does not contain i ((), ("0",), ..): weights, moved to VTCM once by the main thread before the workers
  outputs           = tensors the equations define; inputs = the others
Worker w takes chunks w, w + W, w + 2 W, .. (threads in turn); two slots per worker (depth 2): the fetch of its next chunk is issued before the block
runs on the current one; the store of a slot is joined before the block writes that slot again (two chunks later) and at the end.
The DDR row may be narrower than the block's row (`ddr_cols` < full length): the DMA moves the valid columns only; the block computes the whole row,
the lanes beyond `ddr_cols` are never stored (applicable to blocks without reductions over j only -- a reduction would read them).
Applicability (else ValueError, no kernel): every tensor fmt "row"; index ("i",) or without i; no state, no temp, no per-row (vec) tensors;
runtime parameters = ("rows",).

Plan: chunk (rows per DMA chunk), depth 2.  pick_chunk(): the largest power of two <= 64 with every worker busy (chunk * W <= rows, at least 1)
and the slots within the VTCM budget.  This is a rule, not a search: no price of this form has been measured (phone runs pending)."""
import re

DEPTH = 2
WORKERS = 6
VTCM_BUDGET = 6 << 20                 # bytes for slots + shared (of 8 MiB; the rest for the runtime)
ESIZE = {"float32": 4, "float16": 2}


def roles(p):
    outs = set()
    for line in p["eqs"].strip().splitlines():
        outs.add(line.split("=")[0].strip())
    params = re.match(r"def \w+\((.*)\):", p["signature"]).group(1).split(", ")[2:]
    params = [x for x in params if x not in p["runtime"]]
    stream_in, stream_out, shared, dtype, rows_of = [], [], {}, {}, {}
    if p.get("state") or p.get("temp") or tuple(p["runtime"]) != ("rows",):
        raise ValueError("row stream: state / temp / runtime other than rows")
    for n, t in p["tensors"].items():
        if t.fmt != "row":
            raise ValueError(f"row stream: tensor {n} is {t.fmt}")
        dtype[t.param] = t.dtype
        if tuple(t.index) == ("i",):
            (stream_out if n in outs else stream_in).append(t.param)
        elif any(re.search(r"\bi\b", x) for x in t.index):
            raise ValueError(f"row stream: index {t.index}")
        else:
            if n in outs:
                raise ValueError("row stream: an output without i")
            rows_of.setdefault(t.param, set()).update(int(x) for x in t.index if x.isdigit())
            shared[t.param] = None
    for q in shared:
        shared[q] = (1 + max(rows_of[q])) if rows_of.get(q) else 0          # 0: one row, shape (cols,)
    stream_in, stream_out = sorted(set(stream_in), key=params.index), sorted(set(stream_out), key=params.index)
    return params, stream_in, stream_out, shared, dtype


def pick_chunk(p, rows, workers=WORKERS):
    params, si, so, sh, dt = roles(p)
    cols = int(p["axes"]["j"][1])
    sh_bytes = sum(max(1, r) * cols * ESIZE[dt[q]] for q, r in sh.items())
    c = 64
    while c > 1 and (c * workers > rows or workers * DEPTH * c * cols * sum(ESIZE[dt[q]] for q in si + so) + sh_bytes > VTCM_BUDGET):
        c //= 2
    return c


def kernel(block_text, p, entry, chunk, ddr_cols=None):
    """HexTile text of the standalone kernel: the block's rendered text + worker + prim_func `entry`(<params>, rows, workers)"""
    params, si, so, sh, dt = roles(p)
    cols = int(p["axes"]["j"][1])
    dc = cols if ddr_cols is None else int(ddr_cols)
    if dc != cols and any(x in p["eqs"] for x in ("sum_j", "max_j")):
        raise ValueError("row stream: a narrower DDR row needs a block without reductions over j")
    fn = re.match(r"def (\w+)\(", p["signature"]).group(1) + "_w1"
    assert f"def {fn}(" in block_text, "the rendered block has no one-thread function"
    slot = lambda q: f"{q}_s"
    ni, no = len(si), len(so)
    W = [f"@H.worker", f"def rowstream_worker(tid, nworkers, {', '.join([*params, *(slot(q) for q in si + so), *(f'{q}_v' for q in sh)])}, total):"]
    I = lambda n, s: W.append("    " * n + s)
    I(1, f"nch = H.ceildiv(total, {chunk})")
    I(1, "mine = H.ceildiv(H.max(nch - tid, 0), nworkers)")
    I(1, f'got = H.alloc_ticket_array({DEPTH * max(ni, 1)}, engine="dma")')
    I(1, f'put = H.alloc_ticket_array({DEPTH * no}, engine="dma")')

    def fetch(n, k, s):
        I(n, f"r0 = (tid + ({k}) * nworkers) * {chunk}")
        I(n, f"nr = H.min({chunk}, total - r0)")
        for a, q in enumerate(si):
            I(n, f"got[{s} * {ni} + {a}] = H.dma_submit({slot(q)}[tid, {s}, 0:nr, 0:{dc}], {q}[r0:r0 + nr, :])")
    I(1, "if mine > 0:")
    fetch(2, "0", "0")
    I(1, "for k in H.serial(mine):")
    I(2, f"s = k % {DEPTH}")
    I(2, "if k + 1 < mine:")
    fetch(3, "k + 1", f"((k + 1) % {DEPTH})")
    for a in range(ni):
        I(2, f"H.wait_dma(got[s * {ni} + {a}])")
    I(2, f"if k >= {DEPTH}:")
    for a in range(no):
        I(3, f"H.wait_dma(put[s * {no} + {a}])")
    I(2, f"r0 = (tid + k * nworkers) * {chunk}")
    I(2, f"nr = H.min({chunk}, total - r0)")
    args = [f"{slot(q)}[tid, s, :, :]" if q in si + so else f"{q}_v" for q in params]
    I(2, f"{fn}(0, 1, {', '.join(args)}, nr)")
    for a, q in enumerate(so):
        I(2, f"put[s * {no} + {a}] = H.dma_submit({q}[r0:r0 + nr, :], {slot(q)}[tid, s, 0:nr, 0:{dc}])")
    for back in range(DEPTH):                                         # the stores of the last DEPTH chunks
        I(1, f"if mine > {back}:")
        I(2, f"sl = (mine - 1 - {back}) % {DEPTH}")
        for a in range(no):
            I(2, f"H.wait_dma(put[sl * {no} + {a}])")
    E = [f"@H.prim_func", f"def {entry}({', '.join(f'{q}: H.Tensor' for q in params)}, rows={chunk}, workers={WORKERS}):"]
    J = lambda s: E.append("    " + s)
    J("H.annotate_layout({" + ", ".join(f"{q}: ROW" for q in params) + "})")
    for q in si + so:
        J(f'{slot(q)} = H.alloc_vtcm((workers, {DEPTH}, {chunk}, {cols}), "{dt[q]}")')
    for q, r in sh.items():
        J(f'{q}_v = H.alloc_vtcm({(r, cols) if r else (cols,)}, "{dt[q]}")')
    J("H.annotate_layout({" + ", ".join([f"{slot(q)}: ROW" for q in si + so] + [f"{q}_v: ROW" for q in sh]) + "})")
    for q, r in sh.items():
        if dc != cols:
            J(f"H.fill({q}_v, 0)")
        J(f"ready_{q} = H.dma_submit({q}_v[{'0:' + str(r) + ', ' if r else ''}0:{dc}], {q})")
        J(f"H.wait_dma(ready_{q})")
    J(f"H.work_run(rowstream_worker, H.max(1, H.min(workers, H.ceildiv(rows, {chunk}))), {', '.join([*params, *(slot(q) for q in si + so), *(f'{q}_v' for q in sh)])}, rows)")
    J("H.drain()")
    head = "from tilelang.hexagon import language as H\n\nROW = H.layout.row_major()\n\n\n"
    body = re.sub(r"\n@H\.worker\ndef \w+\(tid, nworkers,.*?(?=\n\n\n|\Z)", "", block_text, flags=re.S)     # the block's own multi-thread worker is not used
    return head + body.rstrip() + "\n\n\n" + "\n".join(W) + "\n\n\n" + "\n".join(E) + "\n"


def tensor_specs(p, rows, ddr_cols=None):
    params, si, so, sh, dt = roles(p)
    cols = int(p["axes"]["j"][1])
    dc = cols if ddr_cols is None else int(ddr_cols)
    sp = {q: dict(shape=[rows, dc], dtype=dt[q]) for q in si + so}
    sp.update({q: dict(shape=[r, dc] if r else [dc], dtype=dt[q]) for q, r in sh.items()})
    return sp
