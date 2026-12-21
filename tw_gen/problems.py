"""Inputs of the generator: equations, formats, lengths, signatures.  Data only; gen.py never looks at the name of a problem.

eqs      one equation per line over the row axis i and the column axis j.  max_j / sum_j mark reductions; where(c, x, -inf): an excluded element.  y = x is a copy.
axes     i, j: (valid length, full length or None, the valid (i) or full (j) length is a multiple of).  Vectors run along j
tensors  name in the equations -> T(parameter, element type, format, index of the leading dimensions as a function of i, ...)
           format   row: rows of consecutive elements | tile: 32 x 32 tiles, two rows interleaved | vec: one element per row | diag: diagonal tiles
           pad_i    what the rows behind the valid ones may hold: "any": any finite value (a tile or diag buffer: up to the next multiple of 32, the height HMX reads; other formats: not written
                    at all is allowed) | 0: must be 0 up to the next multiple of 32 | None: must not be touched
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
