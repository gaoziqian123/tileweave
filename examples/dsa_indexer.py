"""DSA lightning indexer (prefill): the whole operator in one file.

1. the serial program: per token t, pack its q and w rows, one product sequence on the matrix engine, then the finished row of scores;
   before the tokens the keys are packed into weight tiles once.  The token solver (tw_llm/steps/tokens.py) assigns token t to worker
   t % W, keeps the packed q / w and the products in rings, and chooses how far ahead of its finish a worker packs;
2. one line per block that is not a vector block with equations;
3. the equations of the vector blocks (tw_front @block): the q pack is layout_v, the w pack is dsa_w, the key pack is tr_kn.

The cost model (prices, shapes, ring sizes, the code of a plan): tw_llm/steps/schedules/dsa_indexer.py.
"""
from __future__ import annotations

from lang import Row, Tile, block, cols, f16, rows  # noqa: F401
from serial_lang import kernel, matrix, tokens, vector  # noqa: F401


# ---------------------------------------------------------------- 1. the serial program
@kernel
def dsa_indexer(q, k, w, mask, res):
    kt = tr_kn(k)                          # K -> weight tiles, split over the workers
    for t in tokens(T):
        qa = layout_v(q)                   # q[t] -> activation tiles (input ring slot t % qr)
        wa = dsa_w(w)                      # w[t] -> row 0 of activation tiles
        r = score(qa, kt, wa)              # X = relu(qa K^T);  R = w X  (output ring slot t % o_ring)
        res = finish(r, mask)              # res[t] = widen(R row 0) + mask[t]


# ---------------------------------------------------------------- 2. blocks
score  = matrix()
finish = vector()


# ---------------------------------------------------------------- 3. equations
# row 0 of the w activation tiles (row r of a matrix-engine product depends on row r of the activation only, and only row 0 is read)
i = rows("1", multiple=1)
j = cols("heads", multiple=64)


@block(names=dict(x="src", y="dst"))
def dsa_w(x: Row[f16, None]):
    y = x                       >> Tile[f16]


# q rows -> activation tiles
i = rows("kv_rows")
j = cols(128)


@block(name="prepare_v", names=dict(x="v_raw", y="v_tiles"))
def layout_v(x: Row[f16]):
    y = x >> Tile[f16].pad(rows=0).layout("layout")


# K rows -> K^T weight tiles
i = rows("128", multiple=32)
j = cols("kv_rows", multiple=32)


@block(names=dict(x="k_raw", y="k_t"))
def tr_kn(x: Row[f16].T):
    y = x                       >> Tile[f16].pad(rows=None)
