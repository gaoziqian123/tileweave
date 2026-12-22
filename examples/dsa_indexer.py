# DSA lightning indexer (prefill): res[t, s] = sum_h relu(q[t, h] . k[s]) w[t, h] + mask[t, s].
from __future__ import annotations

from lang import Row, Tile, block, cols, f16, matrix, rows, vector  # noqa: F401
from serial_lang import kernel, tokens  # noqa: F401


# ---------------------------------------------------------------- the serial program
@kernel
def dsa_indexer(q, k, w, mask, res):
    kt = tr_kn(k)
    for t in tokens(T):
        qa = layout_v(q)
        wa = dsa_w(w)
        r = score(qa, kt, wa)
        res = finish(r, mask)


# ---------------------------------------------------------------- the blocks
# K rows -> K^T weight tiles, once, split over the workers
i = rows("128", multiple=32)
j = cols("kv_rows", multiple=32)


@block(names=dict(x="k_raw", y="k_t"))
def tr_kn(x: Row[f16].T):
    y = x                       >> Tile[f16].pad(rows=None)


# q[t] rows -> activation tiles
i = rows("kv_rows")
j = cols(128)


@block(name="prepare_v", names=dict(x="v_raw", y="v_tiles"))
def layout_v(x: Row[f16]):
    y = x >> Tile[f16].pad(rows=0).layout("layout")


# w[t] -> row 0 of activation tiles (row r of a product depends on row r of the activation only, and only row 0 is read)
i = rows("1", multiple=1)
j = cols("heads", multiple=64)


@block(names=dict(x="src", y="dst"))
def dsa_w(x: Row[f16, None]):
    y = x                       >> Tile[f16]


@matrix
def score(qa, kt, wa):
    r = wa @ relu(qa @ kt)


@vector
def finish(r, mask):
    res[t] = wide(r[0]) + mask[t]
