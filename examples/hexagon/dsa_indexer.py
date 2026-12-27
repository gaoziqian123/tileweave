# DSA lightning indexer (prefill): res[t, s] = sum_h relu(q[t, h] . k[s]) w[t, h] + mask[t, s].
from __future__ import annotations

from lang import Row, Tile, block, cols, f16, f32, matrix, rows, vector  # noqa: F401
from serial_lang import each, kernel  # noqa: F401


# ---------------------------------------------------------------- the serial program
@kernel
def dsa_indexer_prefill(q, k, w, mask, res):
    kt = tr_rt16(k)
    for t in each(T):
        qa = pack_q(q[t])
        wa = dsa_w(w[t])
        r = score(qa, kt, wa)
        res = finish(r, mask)


# ---------------------------------------------------------------- the blocks
# K rows -> K^T weight tiles, once
i = rows("C")
j = cols("R")


@block
def tr_rt16(x: Row[f16].T):
    y = x                       >> Tile[f16]


# q[t] rows -> activation tiles
i = rows("heads")
j = cols("dim")


@block
def pack_q(x: Row[f16]):
    y = x                       >> Tile[f16]


# w[t] -> row 0 of activation tiles (row r of a product depends on row r of the activation only, and only row 0 is read)
i = rows(1)
j = cols("heads")


@block
def dsa_w(x: Row[f16, None]):
    y = x                       >> Tile[f16]


@matrix
def score(qa, kt, wa):
    r = wa @ relu(qa @ kt)


@vector
def finish(r, mask):
    res[t] = dsa_out(r[0:1], mask[t])


# row 0 of the result tiles + the mask row (float16, -inf where masked)
i = rows(1)
j = cols("keys")


@block
def dsa_out(r: Tile[f16], m: Row[f16]):
    y = f32(r) + m              >> Row[f32]
