"""Inputs of the generator: equations, formats, lengths, signatures.  Data only; gen.py never looks at the name of a problem.

eqs      one equation per line over the row axis i and the column axis j.  max_j / sum_j mark reductions; where(c, x, -inf): an excluded element.  y = x is a copy.
axes     i, j: (valid length, full length or None, the valid (i) or full (j) length is a multiple of).  Vectors run along j
tensors  name in the equations -> T(parameter, element type, format, index of the leading dimensions as a function of i, ...)
           format   row: rows of consecutive elements | tile: 32 x 32 tiles, two rows interleaved | vec: one element per row | diag: diagonal tiles
           pad_i    what the rows behind the valid ones may hold: "any": any finite value (a tile or diag buffer: up to the next multiple of 32, the height HMX reads; other formats: not written
                    at all is allowed) | 0: must be 0 up to the next multiple of 32 | None: must not be touched
                    | "kept": the CALLER keeps the rows behind the valid ones finite (e.g. fills the buffer once); the block may write finite values up to the end of
                    its last bundle (B divides 32) and computes nothing else there (2026-12-21 sched-allops-fix: no rows up to 32 that HMX would read anyway)
           pad_j    the same for columns up to the full length: 0 | None
           init     first value of a state
           absent   the tensor is optional; when the caller passes None every element is this value
state    old name -> new name (updated in place)
facts    compile-time integers -> what they are divisible by
temp     private buffer: (parameter, rows per thread); first index is the thread, rows of the full length
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class T:
    param: str
    dtype: str
    fmt: str
    index: tuple = ("i",)
    pad_i: object = None
    pad_j: object = None
    init: float = None
    layout: str = None          # parameter that holds the layout object, if the buffer does not carry it
    absent: float = None        # optional tensor (the caller may pass None): the value it stands for when absent
    view: str = None            # "T": a transposed view -- element (i, j) of the block is element (j, i) of the buffer (2026-12-21, tw_derive transpose.py)


LOG2E = 1.4426950408889634
ONLINE = """
m2 = max(m, max_j(s))
p = exp2(s - m2)
r = exp2(m - m2)
S2 = S * r + sum_j(p)
"""


def online(scores, probs, diag):
    return dict(scores=T(scores, "float16", "tile"), p=T(probs, "float16", "tile", pad_i="any", pad_j=0), r=T(diag, "float16", "diag", pad_i="any"),
                m=T("maxima", "float32", "vec", init=-10000.), m2=T("maxima", "float32", "vec", pad_i="any"), S=T("sums", "float32", "vec", init=0.), S2=T("sums", "float32", "vec", pad_i="any"))


P = {
    "softmax": dict(
        eqs="s = where(mask > -16, scores + mask * log2e, -inf)" + ONLINE, consts={"log2e": LOG2E},
        axes=dict(i=("rows", None, 1), j=("kv_rows", "BC", 64)), facts={"gqa": 2}, runtime=("rows", "kv_rows"),
        signature="def softmax_worker(tid, nworkers, scores, probabilities, maxima, sums, diagonal, mask, scratch, rows, kv_rows, BC, gqa):",
        tensors=dict(online("scores", "probabilities", "diagonal"), mask=T("mask", "float16", "row", ("i // gqa",), absent=0.)), state=dict(m="m2", S="S2"), temp=("scratch", 4)),
    "softmax_nomask": dict(
        eqs="s = scores" + ONLINE, consts={},
        axes=dict(i=("rows", None, 1), j=("kv_rows", "BC", 64)), facts={}, runtime=("rows", "kv_rows"),
        signature="def softmax_nomask(tid, nworkers, scores, probs, maxima, sums, rescale, scratch, rows, kv_rows, BC):",
        tensors=online("scores", "probs", "rescale"), state=dict(m="m2", S="S2"), temp=("scratch", 4)),
    "layout_q": dict(
        eqs="y = x", consts={}, axes=dict(i=("q_rows * gqa", None, 2), j=("128", "128", 128)), facts={"gqa": 2}, runtime=("q_rows",),
        signature="def prepare_q(tid, nworkers, raw, packed, q_rows, layout, gqa):",
        tensors=dict(x=T("raw", "float16", "row", ("i % gqa", "i // gqa")), y=T("packed", "float16", "tile", pad_i="any", layout="layout")), state={}, temp=None),
    "layout_v": dict(
        eqs="y = x", consts={}, axes=dict(i=("kv_rows", None, 1), j=("128", "128", 128)), facts={}, runtime=("kv_rows",),
        signature="def prepare_v(tid, nworkers, v_raw, v_tiles, kv_rows, layout):",
        tensors=dict(x=T("v_raw", "float16", "row"), y=T("v_tiles", "float16", "tile", pad_i=0, layout="layout")), state={}, temp=None),
    "convert_out": dict(
        eqs="y = x", consts={}, axes=dict(i=("tokens * gqa", None, 2), j=("128", "128", 128)), facts={"gqa": 2}, runtime=("tokens",),
        signature="def store_output(tid, nworkers, src, dst, tokens, gqa):",
        tensors=dict(x=T("src", "float16", "tile"), y=T("dst", "float32", "row", ("i % gqa", "i // gqa"))), state={}, temp=None),
    "norm_out": dict(
        eqs="y = a / s", consts={}, axes=dict(i=("rows", None, 1), j=("cols", "cols", 32)), facts={}, runtime=("rows", "first_row"),
        signature="def norm_out(tid, nworkers, acc, sums, output, first_row, rows, cols):",
        tensors=dict(a=T("acc", "float16", "tile"), s=T("sums", "float32", "vec"), y=T("output", "float32", "row", ("first_row + i",))), state={}, temp=None),
    # GDN prefill (gdn_prefill_v3/kernel_m6.py, phase p3), one head and one chunk of 64 rows: the gated value v' = beta (v - k S) and the decayed q k^T
    "gdn_gate": dict(
        eqs="y = b * (v - u)", consts={}, axes=dict(i=("rows", None, 1), j=("128", "128", 128)), facts={}, runtime=("rows",),
        signature="def gdn_gate(tid, nworkers, v, ks, beta, vp, rows):",
        tensors=dict(v=T("v", "float32", "row"), u=T("ks", "float16", "tile"), b=T("beta", "float32", "vec"), y=T("vp", "float16", "tile", pad_i="any")), state={}, temp=None),
    "gdn_decay": dict(
        eqs="y = x * d", consts={}, axes=dict(i=("rows", None, 1), j=("64", "64", 64)), facts={}, runtime=("rows",),
        signature="def gdn_decay(tid, nworkers, qk, decay, a, rows):",
        tensors=dict(x=T("qk", "float16", "tile"), d=T("decay", "float16", "row"), y=T("a", "float16", "tile", pad_i="any")), state={}, temp=None),
}

# ---------------------------------------------------------------- 2026-12-21 derive-allops: blocks of the other core-table kernels
# FA decode v3 (fa_decode_v3/kernel.py, mode 5, csm=2): the column-parallel softmax of one KV block (csm_max, csm_exp: one call per thread on its
# column range, the caller combines the partials) and the normalising store of one KV head (store_rows_norm, hnorm=1).
P["fad_max"] = dict(
    eqs="s = where(mask > -16, scores + mask * log2e, -inf)\ncs = s\npm = max_j(s)", consts={"log2e": LOG2E},
    axes=dict(i=("rows", None, 1), j=("kv_cols", "width", 64)), facts={}, runtime=("rows", "kv_cols"),
    signature="def fad_max(tid, nworkers, scores, cs, pm, mask, rows, kv_cols, width):",
    tensors=dict(scores=T("scores", "float16", "tile"), cs=T("cs", "float16", "row", pad_i="any"), pm=T("pm", "float16", "vec", pad_i="any"),
                 mask=T("mask", "float16", "row", ("0",), absent=0.)), state={}, temp=None)
P["fad_exp"] = dict(
    eqs="p = exp2(cs - m)\nps = sum_j(p)", consts={},
    axes=dict(i=("rows", None, 1), j=("kv_cols", "width", 64)), facts={}, runtime=("rows", "kv_cols"), order=(("cs", "m"),),
    signature="def fad_exp(tid, nworkers, cs, m, p, ps, rows, kv_cols, width):",
    tensors=dict(cs=T("cs", "float16", "row"), m=T("m", "float16", "vec"), p=T("p", "float16", "tile", pad_i="kept", pad_j=0),
                 ps=T("ps", "float32", "vec", pad_i="any")), state={}, temp=None)
P["fad_norm"] = dict(
    eqs="y = where(s > 0, a / s, 0)", consts={}, axes=dict(i=("rows", None, 1), j=("128", "128", 128)), facts={}, runtime=("rows",),
    signature="def fad_norm(tid, nworkers, a, s, y, rows):",
    tensors=dict(a=T("a", "float16", "tile"), s=T("s", "float32", "vec"), y=T("y", "float32", "row")), state={}, temp=None)
# GDN decode (gdn_decode/kernel.py, one value head, one token; per thread): the state update and the output of the token.  Not a block: the projections
# k^T S and q^T S (a sum over the rows i of S: no reduction over i in the language).
P["gdd_update"] = dict(
    eqs="y = S * a + k * u", consts={}, axes=dict(i=("128", None, 128), j=("128", "128", 128)), facts={}, runtime=(),
    signature="def gdd_update(tid, nworkers, S, a, k, ub):",
    tensors=dict(S=T("S", "float32", "row"), a=T("a", "float32", "vec", ("0",)), k=T("k", "float32", "vec"), u=T("ub", "float32", "row", ()),
                 y=T("S", "float32", "row")), state={}, temp=None)
P["gdd_out"] = dict(
    eqs="u = b * (v - a * sk)\no = a * oq + qk * u", consts={}, axes=dict(i=("1", None, 1), j=("128", "128", 128)), facts={}, runtime=(),
    signature="def gdd_out(tid, nworkers, v, sk, oq, a, b, qk, ub, o):",
    tensors=dict(v=T("v", "float32", "row", ()), sk=T("sk", "float32", "row", ()), oq=T("oq", "float32", "row", ()), a=T("a", "float32", "vec", ("0",)),
                 b=T("b", "float32", "vec", ("0",)), qk=T("qk", "float32", "vec", ("0",)), u=T("ub", "float32", "row", ()), o=T("o", "float16", "row", ())),
    state={}, temp=None)
# gdd_dot (qk = sum_j(q * k) of the float32 rows): a block since 2026-12-21 derive-allops2 (float32 row sums, device_hexagon.SUM_IN_TYPES / R26); before,
# derive refused it and the kernel kept its own dot.
P["gdd_dot"] = dict(
    eqs="qk = sum_j(q * k)", consts={}, axes=dict(i=("1", None, 1), j=("128", "128", 128)), facts={}, runtime=(),
    signature="def gdd_dot(tid, nworkers, qr, kr, dot):",
    tensors=dict(q=T("qr", "float32", "row", ()), k=T("kr", "float32", "row", ()), qk=T("dot", "float32", "vec", pad_i="any")), state={}, temp=None)
# GEMM prefill packed v2 (gemm_prefill_packed_v2/kernel.py): the activation rows of one task (2 rows of the staging buffer) -> HMX activation tiles
# (prepare_activation's convert_layout), and the FP16 HMX accumulator of one chunk -> FP32 rows of the output stage (stage_output).  Not blocks: the DMA
# rings, the HMX products.
P["gp_act"] = dict(
    eqs="y = x", consts={}, axes=dict(i=("2", None, 2), j=("K", "K", 64)), facts={}, runtime=(),
    signature="def gp_act(tid, nworkers, src, dst, K):",
    tensors=dict(x=T("src", "float16", "row"), y=T("dst", "float16", "tile")), state={}, temp=None)
P["gp_stage"] = dict(
    eqs="y = x", consts={}, axes=dict(i=("rows", None, 1), j=("cols", "cols", 32)), facts={}, runtime=("rows",),
    signature="def gp_stage(tid, nworkers, src, dst, rows, cols):",
    tensors=dict(x=T("src", "float16", "tile"), y=T("dst", "float32", "row")), state={}, temp=None)
# GEMM decode (gemm_decode/kernel.py): the dot products of one DMA group of weight rows with the activation (one result per row).  Not a block: the DMA.
P["gd_dot"] = dict(
    eqs="y = sum_j(w * x)", consts={}, axes=dict(i=("rows", None, 1), j=("K", "padded_k", 64)), facts={}, runtime=("rows", "K"),
    signature="def gd_dot(tid, nworkers, w, x, y, rows, K, padded_k):",
    tensors=dict(w=T("w", "float16", "row"), x=T("x", "float16", "row", (), pad_j=0), y=T("y", "float32", "vec", pad_i="any")), state={}, temp=None)
# KDA prefill (kda_prefill/kernel.py, frozen; the derived kernel is a copy): per head and 64-token chunk.
#   kda_r: phase B  R = beta v - P  (P = the HMX tile bkg S^T), written as HMX weight tiles
#   kda_o: phase D  O = s (O_inter + O_intra)  (the scale as a float32 input: R12 would keep a sum of two float16 tiles in float16)
#   kda_s: phase D  S = S e^{max(G_C, -87)} + dS  (the decay row computed by the kernel)
#   row_half: pack_state's float32 -> float16 copy of S (the transpose that follows is not a block)
# Not blocks: the e^x of float32 values (no natural exp in the block language; exp2 is float16 only), the prefix sums over tokens, the diagonal blocks
# (lane rotations, forward substitution), every transpose.
P["kda_r"] = dict(
    eqs="y = b * v - p", consts={}, axes=dict(i=("64", None, 64), j=("128", "128", 128)), facts={}, runtime=(),
    signature="def kda_r(tid, nworkers, pin, b, v, y):",
    tensors=dict(p=T("pin", "float16", "tile"), b=T("b", "float32", "vec"), v=T("v", "float32", "row"), y=T("y", "float16", "tile")), state={}, temp=None)
P["kda_o"] = dict(
    eqs="y = a * s + c * s", consts={}, axes=dict(i=("64", None, 64), j=("128", "128", 128)), facts={}, runtime=(),
    signature="def kda_o(tid, nworkers, a, c, s, y):",
    tensors=dict(a=T("a", "float16", "tile"), c=T("c", "float16", "tile"), s=T("s", "float32", "vec", ("0",)), y=T("y", "float32", "row")), state={}, temp=None)
P["kda_s"] = dict(
    eqs="y = S * d + e", consts={}, axes=dict(i=("128", None, 128), j=("128", "128", 128)), facts={}, runtime=(),
    signature="def kda_s(tid, nworkers, S, d, e):",
    tensors=dict(S=T("S", "float32", "row"), d=T("d", "float32", "row", ()), e=T("e", "float16", "tile"), y=T("S", "float32", "row")), state={}, temp=None)
P["row_half"] = dict(
    eqs="y = x", consts={}, axes=dict(i=("rows", None, 1), j=("128", "128", 128)), facts={}, runtime=("rows",),
    signature="def row_half(tid, nworkers, src, dst, rows):",
    tensors=dict(x=T("src", "float32", "row"), y=T("dst", "float16", "row")), state={}, temp=None)
# Mamba2 SSD prefill v2 (mamba2_prefill_v2/kernel.py, ZRD=0 path; the derived kernel is a copy): per head and 64-token chunk.
#   m_x: x_tiles  X = x and X~ = x w (w = dt_s e^{cum_end - cum_s} per row s), both as HMX weight tiles
#   m_y: phase B  y = y_diag + y_off e^{cum_l}  (the factor row computed by the kernel)
#   m_s: phase B  S = S e^{cum_end} + dS
#   row_tile16: float32 rows -> float16 HMX tiles (C activation tiles of prep_group, S^T weight tiles of phase A)
#   gp_stage (above) for job_unpack (CB tiles -> float32 rows), row_half for prep_group's B -> float16 rows
# Not blocks: softplus / log / e^x of float32 values, the prefix sum, the L recurrence, every transpose.
P["m_x"] = dict(
    eqs="xc = x\nxw = x * w", consts={}, axes=dict(i=("64", None, 64), j=("64", "64", 64)), facts={}, runtime=(),
    signature="def m_x(tid, nworkers, x, w, xc, xw):",
    tensors=dict(x=T("x", "float32", "row"), w=T("w", "float32", "vec"), xc=T("xc", "float16", "tile"), xw=T("xw", "float16", "tile")), state={}, temp=None)
P["m_y"] = dict(
    eqs="y = a + c * e", consts={}, axes=dict(i=("64", None, 64), j=("64", "64", 64)), facts={}, runtime=(),
    signature="def m_y(tid, nworkers, a, c, e, y):",
    tensors=dict(a=T("a", "float16", "tile"), c=T("c", "float16", "tile"), e=T("e", "float32", "vec"), y=T("y", "float32", "row")), state={}, temp=None)
P["m_s"] = dict(
    eqs="y = S * d + e", consts={}, axes=dict(i=("128", None, 128), j=("64", "64", 64)), facts={}, runtime=(),
    signature="def m_s(tid, nworkers, S, d, e):",
    tensors=dict(S=T("S", "float32", "row"), d=T("d", "float32", "vec", ("0",)), e=T("e", "float16", "tile"), y=T("S", "float32", "row")), state={}, temp=None)
P["row_tile16"] = dict(
    eqs="y = x", consts={}, axes=dict(i=("rows", None, 2), j=("width", "width", 64)), facts={}, runtime=("rows",),
    signature="def row_tile16(tid, nworkers, src, dst, rows, width):",
    tensors=dict(x=T("src", "float32", "row"), y=T("dst", "float16", "tile")), state={}, temp=None)
# DSA indexer (dsa_indexer/kernel.py, frozen; the derived kernel is a copy): the q pack is layout_v (rows of q -> activation tiles); dsa_w: row 0 of the w
# activation tiles (the other rows: anything -- row r of an HMX product depends on row r of the activation only, and only row 0 is
# read), heads a multiple of 64 (a float16 tile output has no narrow end, R17; the kernel keeps its own code otherwise).  Not blocks: the k pack (a transpose), the output stage res = widen(o row 0) + mask (-inf of the mask must stay -inf:
# block constants are clamped to the lowest float16 (R9) and no device fact says the float16 add keeps an infinity; the kernel muxes it).
P["dsa_w"] = dict(
    eqs="y = x", consts={}, axes=dict(i=("1", None, 1), j=("heads", "heads", 64)), facts={}, runtime=(),
    signature="def dsa_w(tid, nworkers, src, dst, heads):",
    tensors=dict(x=T("src", "float16", "row", ()), y=T("dst", "float16", "tile", pad_i="any")), state={}, temp=None)

# ---------------------------------------------------------------- 2026-12-21 derive-allops2: blocks with reductions / scans over the row axis (R27) and
# natural exp / log (R25)
# GDN decode (gdn_decode/kernel.py): the projections of the state, sk = k^T S and oq = q^T S (sums over the rows i of S, one value per column j)
P["gdd_proj"] = dict(
    eqs="sk = sum_i(k * S)\noq = sum_i(q * S)", consts={}, axes=dict(i=("128", None, 128), j=("128", "128", 128)), facts={}, runtime=(),
    signature="def gdd_proj(tid, nworkers, S, kv, qv, skr, oqr):",
    tensors=dict(S=T("S", "float32", "row"), k=T("kv", "float32", "vec"), q=T("qv", "float32", "vec"), sk=T("skr", "float32", "row", ()),
                 oq=T("oqr", "float32", "row", ())), state={}, temp=None)
# KDA prefill (kda_prefill/kernel.py, frozen; the derived kernel is a copy), per head and 64-token chunk:
#   kda_g:  G = cumsum_t g (in place; a_load)
#   kda_a:  qg = q e^max(G, -20), bkg = beta (k e^max(G, -20)), kd = k e^max(G_63 - G, -20)            (a_operands, inter-chunk operands)
#   kda_l:  rows 32..63: lq = q f, lk = beta (k f), f = e^max(G - G_32, -20)                            (a_operands, off-diagonal sub-block)
#   kda_rk: rows 0..31: rk = k e^max(G_32 - G, -20)                                                     (a_operands)
P["kda_g"] = dict(
    eqs="y = cumsum_i(x)", consts={}, axes=dict(i=("64", None, 64), j=("128", "128", 128)), facts={}, runtime=(),
    signature="def kda_g(tid, nworkers, gt):",
    tensors=dict(x=T("gt", "float32", "row"), y=T("gt", "float32", "row")), state={}, temp=None)
P["kda_a"] = dict(
    eqs="eg = exp(max(g, -20))\nqg = q * eg\nbkg = b * (k * eg)\nkd = k * exp(max(gc - g, -20))", consts={},
    axes=dict(i=("64", None, 64), j=("128", "128", 128)), facts={}, runtime=(),
    signature="def kda_a(tid, nworkers, gt, q, k, beta, qg, bkg, kd):",
    tensors=dict(g=T("gt", "float32", "row"), gc=T("gt", "float32", "row", ("63",)), q=T("q", "float32", "row"), k=T("k", "float32", "row"),
                 b=T("beta", "float32", "vec"), qg=T("qg", "float16", "tile"), bkg=T("bkg", "float16", "tile"), kd=T("kd", "float16", "row")), state={}, temp=None)
P["kda_l"] = dict(
    eqs="f = exp(max(x - gr, -20))\nlq = q * f\nlk = b * (k * f)", consts={},
    axes=dict(i=("32", None, 32), j=("128", "128", 128)), facts={}, runtime=(),
    signature="def kda_l(tid, nworkers, gt, q, k, beta, lq, lk):",
    tensors=dict(x=T("gt", "float32", "row", ("i + 32",)), gr=T("gt", "float32", "row", ("32",)), q=T("q", "float32", "row", ("i + 32",)),
                 k=T("k", "float32", "row", ("i + 32",)), b=T("beta", "float32", "vec", ("i + 32",)), lq=T("lq", "float16", "tile"), lk=T("lk", "float16", "tile")),
    state={}, temp=None)
P["kda_rk"] = dict(
    eqs="y = k * exp(max(gr - g, -20))", consts={}, axes=dict(i=("32", None, 32), j=("128", "128", 128)), facts={}, runtime=(),
    signature="def kda_rk(tid, nworkers, gt, k, rk):",
    tensors=dict(g=T("gt", "float32", "row"), gr=T("gt", "float32", "row", ("32",)), k=T("k", "float32", "row"), y=T("rk", "float16", "row")), state={}, temp=None)
# Mamba2 SSD prefill v2 prep_scalars, per chunk, all heads (columns = heads, padded to hp): dt_s = softplus(dt + bias) (the ggml form: x above 20 stays x),
# cum = cumsum_t(dt_s A) (in place in the dt buffer, as the kernel).  softplus is written log1p(e^v) = log(u) e^v / (u - 1), u = 1 + e^v (e^v when u
# rounds to 1): the kernel's log(1 + e^v) loses e^v below the float32 epsilon of 1 (host check dt_tiny: NMSE 9e-2 against FP64 > 2e-7).
P["m_prep"] = dict(
    eqs="v = dt + bias\nx = exp(v)\nu = 1 + x\ndts = where(v > 20, v, where(u - 1 > 0, log(u) * x / (u - 1), x))\ncum = cumsum_i(dts * a)", consts={},
    axes=dict(i=("64", None, 64), j=("hp", "hp", 32)), facts={}, runtime=(),
    signature="def m_prep(tid, nworkers, raw, hv, dts, hp):",
    tensors=dict(dt=T("raw", "float32", "row"), bias=T("hv", "float32", "row", ("1",)), a=T("hv", "float32", "row", ("0",)), dts=T("dts", "float32", "row"),
                 cum=T("raw", "float32", "row")), state={}, temp=None)
# FA decode v3 csm_softmax (mode 5, csm=2): the main-thread merges of the per-thread partials of csm_max / csm_exp (rows = the threads, columns = the
# query rows of the KV head; R27 two-stage reduction):
#   csm_max: rm = max over the threads of the partial maxima; m_row = max(rm, half(m)); m' = max(m, rm); f = 2^half(m - m'); l' = l f
#   csm_sum: l' = l + sum over the threads of the partial sums
P["csm_max"] = dict(
    eqs="rm = max_i(pm)\nmrow = max(rm, half(m))\nmc = max(m, rm)\nf = exp2(half(m - mc))\nS2 = S * f", consts={},
    axes=dict(i=("nw", None, 1), j=("64", "64", 64)), facts={}, runtime=("nw",),
    signature="def csm_max(tid, nworkers, pmax, maxima, mrow, sums, fac, nw):",
    tensors=dict(pm=T("pmax", "float16", "row"), m=T("maxima", "float32", "row", ()), S=T("sums", "float32", "row", ()), mrow=T("mrow", "float16", "row", ()),
                 mc=T("maxima", "float32", "row", ()), f=T("fac", "float16", "row", ()), S2=T("sums", "float32", "row", ())), state={}, temp=None)
P["csm_sum"] = dict(
    eqs="S2 = S + sum_i(ps)", consts={}, axes=dict(i=("nw", None, 1), j=("64", "64", 64)), facts={}, runtime=("nw",),
    signature="def csm_sum(tid, nworkers, psum, sums, nw):",
    tensors=dict(ps=T("psum", "float32", "row"), S=T("sums", "float32", "row", ()), S2=T("sums", "float32", "row", ())), state={}, temp=None)
# Transposes as layout maps (tw_derive transpose.py): y = x, x the transposed view of a row buffer (element (i, j) of the block = element (j, i) of the
# buffer).  Block rows i = the buffer's columns, block columns j = the buffer's rows.
#   tr_kn  : FA decode / prefill prepare_kn and the DSA indexer key pack: K rows [KV row, dim] -> K^T HMX tiles [dim, KV row], kv_rows at run time
#   tr_rr16: a float16 row buffer -> its transpose, row buffer (KDA kr/ql/kl, Mamba2 b16, GDN sh/kh)
#   tr_rr32: a float32 row buffer -> its transpose, row buffer (Mamba2 state s32 <-> state)
P["tr_kn"] = dict(
    eqs="y = x", consts={}, axes=dict(i=("128", None, 32), j=("kv_rows", "kv_rows", 32)), facts={}, runtime=(),
    signature="def tr_kn(tid, nworkers, k_raw, k_t, kv_rows):",
    tensors=dict(x=T("k_raw", "float16", "row", view="T"), y=T("k_t", "float16", "tile")), state={}, temp=None)
for _w, _ty in ((16, "float16"), (32, "float32")):
    P[f"tr_rr{_w}"] = dict(
        eqs="y = x", consts={}, axes=dict(i=("C", None, 32), j=("R", "R", 32)), facts={}, runtime=("C",),
        signature=f"def tr_rr{_w}(tid, nworkers, src, dst, C, R):",
        tensors=dict(x=T("src", _ty, "row", view="T"), y=T("dst", _ty, "row")), state={}, temp=None)

# ---------------------------------------------------------------- 2026-12-21 derive-allops3: GDN prefill (tileweave/tw_llm/steps/blocks/gdn, kernel_m6 phases), per head
#   gdn_o5 : p5  o = (o_inter + o_intra) / sqrt(128), the two HMX float16 tiles added in float32 (wide, R30), float32 rows of the output stage
#   gdn_s6 : p6  S = S lam_63 + U (U = the HMX tile k^T dt) in place, and its float16 rows for the transpose into the next state tiles (32 rows x 128)
#   gdn_d4 : p4  dt rows = delta * d_i, d = row 63 of the decay matrix, 0 where d is 0 (the kernel's select: an underflowed decay gives +0 for any delta)
#   gdn_sp : p_state_pack  the float32 rows of S0 copied into the state rows and rounded to float16 rows for the transpose into the state tiles
#   gdn_pk : p1a  float32 rows of k -> float16 tiles, scaled tiles (row scale lamh_i), float16 rows, column-order tiles (pack_f32_row_tiles)
#   gdn_pq : p1b  the same for q: tiles and scaled tiles only
#   tr_rt16: a float16 row buffer -> the transpose as HMX tiles (row -> tile transposed view), lengths given by the caller (the state / dt tiles)
P["gdn_o5"] = dict(
    eqs="y = (wide(a) + wide(c)) * s", consts={"s": 0.08838834764831845}, axes=dict(i=("64", None, 64), j=("128", "128", 128)), facts={}, runtime=(),
    signature="def gdn_o5(tid, nworkers, oi, oa, out):",
    tensors=dict(a=T("oi", "float16", "tile"), c=T("oa", "float16", "tile"), y=T("out", "float32", "row")), state={}, temp=None)
P["gdn_s6"] = dict(
    eqs="y = S * d + e\nh = y", consts={}, axes=dict(i=("32", None, 32), j=("128", "128", 128)), facts={}, runtime=(),
    signature="def gdn_s6(tid, nworkers, sr, lam, su, h):",
    tensors=dict(S=T("sr", "float32", "row"), d=T("lam", "float32", "vec", ("63",)), e=T("su", "float16", "tile"), y=T("sr", "float32", "row"),
                 h=T("h", "float16", "row")), state={}, temp=None)
P["gdn_d4"] = dict(
    eqs="y = where(d > 0, x * d, 0)", consts={}, axes=dict(i=("64", None, 64), j=("64", "64", 64)), facts={}, runtime=(),
    signature="def gdn_d4(tid, nworkers, delta, dl, h):",
    tensors=dict(x=T("delta", "float16", "tile"), d=T("dl", "float16", "vec"), y=T("h", "float16", "row")), state={}, temp=None)
P["gdn_sp"] = dict(
    eqs="y = x\nh = x", consts={}, axes=dict(i=("32", None, 32), j=("128", "128", 128)), facts={}, runtime=(),
    signature="def gdn_sp(tid, nworkers, raw, sr, h):",
    tensors=dict(x=T("raw", "float32", "row"), y=T("sr", "float32", "row"), h=T("h", "float16", "row")), state={}, temp=None)
P["gdn_pk"] = dict(
    eqs="t = x\ntp = x * l\nr = x\nc = x", consts={}, axes=dict(i=("64", None, 64), j=("128", "128", 128)), facts={}, runtime=(),
    signature="def gdn_pk(tid, nworkers, src, tiles, scaled, rows16, lamh, ctiles):",
    tensors=dict(x=T("src", "float32", "row"), l=T("lamh", "float16", "vec"), t=T("tiles", "float16", "tile"), tp=T("scaled", "float16", "tile"),
                 r=T("rows16", "float16", "row"), c=T("ctiles", "float16", "tile")), state={}, temp=None)
P["gdn_pq"] = dict(
    eqs="t = x\ntp = x * l", consts={}, axes=dict(i=("64", None, 64), j=("128", "128", 128)), facts={}, runtime=(),
    signature="def gdn_pq(tid, nworkers, src, tiles, scaled, lamh):",
    tensors=dict(x=T("src", "float32", "row"), l=T("lamh", "float16", "vec"), t=T("tiles", "float16", "tile"), tp=T("scaled", "float16", "tile")), state={}, temp=None)
P["tr_rt16"] = dict(
    eqs="y = x", consts={}, axes=dict(i=("C", None, 32), j=("R", "R", 32)), facts={}, runtime=("C",),
    signature="def tr_rt16(tid, nworkers, src, dst, C, R):",
    tensors=dict(x=T("src", "float16", "row", view="T"), y=T("dst", "float16", "tile")), state={}, temp=None)
# KDA prefill (derive-allops3, batch-2 "not attempted" sites), per head and chunk:
#   kda_ct: kd16 -> kd_ct and vnew16 -> vnew_ct  float16 rows -> HMX weight tiles (the tile order is the destination buffer's layout)
#   kda_vr: vnew_t -> vnew16                      float16 HMX output tiles -> float16 rows (phase_c)
P["kda_ct"] = dict(
    eqs="y = x", consts={}, axes=dict(i=("64", None, 64), j=("128", "128", 128)), facts={}, runtime=(),
    signature="def kda_ct(tid, nworkers, src, dst):",
    tensors=dict(x=T("src", "float16", "row"), y=T("dst", "float16", "tile")), state={}, temp=None)
P["kda_vr"] = dict(
    eqs="y = x", consts={}, axes=dict(i=("64", None, 64), j=("128", "128", 128)), facts={}, runtime=(),
    signature="def kda_vr(tid, nworkers, src, dst):",
    tensors=dict(x=T("src", "float16", "tile"), y=T("dst", "float16", "row")), state={}, temp=None)
# GDN prefill p1b (derive-allops3, R31): the decay matrix of the chunk, rows t, columns s: 2^clamp((gamma_t - gamma_s) log2 e, -20 log2 e, 0) below the
# diagonal, 1 on it, 0 above (the kernel's keep_insert); gamma per row (vec) and as one row for every t (row, index ()).  log2 e and -20 log2 e as the
# kernel holds them in float16 (0x3DC5, 0xCF37).
P["gdn_dc"] = dict(
    eqs="e = exp2(max(min((gi - gj) * l2e, 0), lo))\nd = where(i + 1 > j, where(i > j, e, 1), 0)", consts={"l2e": 1.4423828125, "lo": -28.859375},
    axes=dict(i=("64", None, 64), j=("64", "64", 64)), facts={}, runtime=(),
    signature="def gdn_dc(tid, nworkers, gamma, decay):",
    tensors=dict(gi=T("gamma", "float16", "vec"), gj=T("gamma", "float16", "row", ()), d=T("decay", "float16", "row")), state={}, temp=None)

# ---------------------------------------------------------------- 2026-12-22 qwen35-ops-a: small operators of Qwen3.5-0.8B (llama.cpp src/models/qwen35.cpp @ 03ab4fa02), float32 rows
# in and out as the ggml graph (activations F32).  One call = rows of one tensor; the caller splits nothing else.  rsqrt: tw_derive device_hexagon RSQRT_FORM.
#   qw_rms1024 : layer norm / final norm   y = x rsqrt(mean_j x^2 + eps) w   (ggml RMS_NORM_MUL; w = 1 + w_hf, pre-added at conversion as ggml), hidden 1024
#   qw_rms256  : q_norm / k_norm of the gated-attention layers, the same on rows of 256 (one row per token and head)
#   qw_gnorm128: GDN output gated norm   y = x rsqrt(mean_j x^2 + eps) w silu(z)   (build_norm_gated), rows of 128 (token, value head)
#   qw_l2n128  : GDN q / k L2 norm   y = x rsqrt(sum_j x^2 + eps)   (build_gdn_l2_norm = rms_norm(x, eps / n) / sqrt(n)), rows of 128 (token, key head)
#   qw_add1024 : residual add, hidden 1024
#   qw_swiglu  : FFN silu(g) u, rows of 3584 (ggml GLU SWIGLU, split form)
#   qw_sgate   : gated attention output  x sigmoid(gate), rows of 2048
#   qw_beta64  : beta = sigmoid(b) of the [T, 16] tensor: one row per token, the 16 heads in a row of 64 lanes (the caller moves the 16 valid columns in
#                and out, the other lanes are computed and never stored; the 32-lane form R17 renders add / sub / mul / max only)
#   qw_gdec64  : g = softplus(a + dt) ssm_a (ssm_a = -exp(A_log), a weight as in ggml qwen35.cpp:418), the same rows of 64 lanes; dt / ssm_a per head (row 1 / 0
#                of hw).  softplus in the exact log1p form of m_prep (x above 20 stays x, the ggml rule).
# sigmoid(t) = 1 / (1 + exp(min(-t, 80))): the bound keeps exp finite (an infinite operand of the reciprocal primitive is not defined); for t < -80
# the value is below 2e-35 either way.
_SIG = "(1 / (1 + exp(min(0 - {0}, 80))))"
for _n, _w in (("qw_rms1024", 1024), ("qw_rms256", 256)):
    P[_n] = dict(
        eqs="ss = sum_j(x * x)\nr = rsqrt(ss * c + eps)\ny = x * r * w", consts={"c": 1.0 / _w, "eps": 1e-6},
        axes=dict(i=("rows", None, 1), j=(str(_w), str(_w), 64)), facts={}, runtime=("rows",),
        signature=f"def {_n}(tid, nworkers, x, w, y, rows):",
        tensors=dict(x=T("x", "float32", "row"), w=T("w", "float32", "row", ()), y=T("y", "float32", "row")), state={}, temp=None)
P["qw_gnorm128"] = dict(
    eqs="ss = sum_j(x * x)\nr = rsqrt(ss * c + eps)\ny = x * r * w * (z * " + _SIG.format("z") + ")", consts={"c": 1.0 / 128, "eps": 1e-6},
    axes=dict(i=("rows", None, 1), j=("128", "128", 64)), facts={}, runtime=("rows",),
    signature="def qw_gnorm128(tid, nworkers, x, z, w, y, rows):",
    tensors=dict(x=T("x", "float32", "row"), z=T("z", "float32", "row"), w=T("w", "float32", "row", ()), y=T("y", "float32", "row")), state={}, temp=None)
P["qw_l2n128"] = dict(
    eqs="ss = sum_j(x * x)\ny = x * rsqrt(ss + eps)", consts={"eps": 1e-6},
    axes=dict(i=("rows", None, 1), j=("128", "128", 64)), facts={}, runtime=("rows",),
    signature="def qw_l2n128(tid, nworkers, x, y, rows):",
    tensors=dict(x=T("x", "float32", "row"), y=T("y", "float32", "row")), state={}, temp=None)
P["qw_add1024"] = dict(
    eqs="y = a + b", consts={}, axes=dict(i=("rows", None, 1), j=("1024", "1024", 64)), facts={}, runtime=("rows",),
    signature="def qw_add1024(tid, nworkers, a, b, y, rows):",
    tensors=dict(a=T("a", "float32", "row"), b=T("b", "float32", "row"), y=T("y", "float32", "row")), state={}, temp=None)
P["qw_swiglu"] = dict(
    eqs="y = g * " + _SIG.format("g") + " * u", consts={}, axes=dict(i=("rows", None, 1), j=("3584", "3584", 64)), facts={}, runtime=("rows",),
    signature="def qw_swiglu(tid, nworkers, gate, up, y, rows):",
    tensors=dict(g=T("gate", "float32", "row"), u=T("up", "float32", "row"), y=T("y", "float32", "row")), state={}, temp=None)
P["qw_sgate"] = dict(
    eqs="y = x * " + _SIG.format("g"), consts={}, axes=dict(i=("rows", None, 1), j=("2048", "2048", 64)), facts={}, runtime=("rows",),
    signature="def qw_sgate(tid, nworkers, x, g, y, rows):",
    tensors=dict(x=T("x", "float32", "row"), g=T("g", "float32", "row"), y=T("y", "float32", "row")), state={}, temp=None)
P["qw_beta64"] = dict(
    eqs="y = " + _SIG.format("b"), consts={}, axes=dict(i=("rows", None, 1), j=("64", "64", 64)), facts={}, runtime=("rows",),
    signature="def qw_beta64(tid, nworkers, b, y, rows):",
    tensors=dict(b=T("b", "float32", "row"), y=T("y", "float32", "row")), state={}, temp=None)
P["qw_gdec64"] = dict(
    eqs="v = a + dt\nx = exp(v)\nu = 1 + x\nsp = where(v > 20, v, where(u - 1 > 0, log(u) * x / (u - 1), x))\ng = sp * an", consts={},
    axes=dict(i=("rows", None, 1), j=("64", "64", 64)), facts={}, runtime=("rows",),
    signature="def qw_gdec64(tid, nworkers, a, hw, g, rows):",
    tensors=dict(a=T("a", "float32", "row"), dt=T("hw", "float32", "row", ("1",)), an=T("hw", "float32", "row", ("0",)), g=T("g", "float32", "row")),
    state={}, temp=None)
# the gated norm as ggml runs it (two HTP ops: RMS_NORM_MUL, then silu(z) * y): the unfused pair, so that the n column has no fusion that ggml does not do
#   qw_rms128   : y = x rsqrt(mean_j x^2 + eps) w on rows of 128          qw_swiglu128 : y = silu(g) u on rows of 128
P["qw_rms128"] = dict(P["qw_rms256"], consts={"c": 1.0 / 128, "eps": 1e-6}, axes=dict(i=("rows", None, 1), j=("128", "128", 64)),
                      signature="def qw_rms128(tid, nworkers, x, w, y, rows):")
P["qw_swiglu128"] = dict(P["qw_swiglu"], axes=dict(i=("rows", None, 1), j=("128", "128", 64)), signature="def qw_swiglu128(tid, nworkers, gate, up, y, rows):")
