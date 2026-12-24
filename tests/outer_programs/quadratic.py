# No operator: regression with a quadratic kernel, scaled by the largest weight of the row.
#   out[m] = sum_n (x_m . w_n)^2 v_n / max(1, max_n (x_m . w_n)^2)
from __future__ import annotations

from lang import Diag, Row, State, Tile, Vec, block, cols, f16, f32, matrix, rows, transfer, vector  # noqa: F401
from serial_lang import kernel, steps  # noqa: F401

SHAPE = ["M", "N"]
DERIVED = {"D": "64", "P": "64"}


@kernel
def quadratic(X: "float16[M, D]", W: "float16[N, D]", V: "float16[N, P]", out: "float32[M, P]"):
    for at in steps(M, "BR"):
        x_raw = fetch_x(X, at)
        x_tiles = layout_x(x_raw, at)
        top, acc = 1, 0
        for on in steps(N, "BC"):
            w_raw = fetch_w(W, on)
            v_raw = fetch_v(V, on)
            w_tiles = layout_w(w_raw, on)
            s = multiply_xw(x_tiles, w_tiles, at, on)
            v_tiles = layout_v(v_raw, on)
            p, keep, top = weigh(s, top, at, on)
            acc = gather(p, keep, v_tiles, acc, at, on)
        y_rows = to_rows(acc, at)
        out = store(y_rows, at)


@transfer
def fetch_x(X, at):
    x_raw = X[at]


@transfer
def fetch_w(W, on):
    w_raw = W[on]


@transfer
def fetch_v(V, on):
    v_raw = V[on]


i = rows("at")
j = cols(64)


@block
def layout_x(x: Row[f16]):
    y = x                       >> Tile[f16]


i = rows(64)
j = cols("on")


@block
def layout_w(x: Row[f16].T):
    y = x                       >> Tile[f16]


@matrix
def multiply_xw(x_tiles, w_tiles, at, on):
    s = x_tiles @ w_tiles


i = rows("on")
j = cols(64)


@block
def layout_v(x: Row[f16]):
    y = x                       >> Tile[f16]


i = rows()
j = cols("on")


@block
def weigh(s: Tile[f16], m: State[Vec[f32]] = 1.):
    q  = s * s
    m2 = max(m, max_j(f16(q)))
    p  = q / m2                 >> Tile[f16]
    r  = m / m2                 >> Diag[f16]
    m  = m2


@matrix
def gather(p, keep, v_tiles, acc, at, on):
    acc = keep @ acc + p @ v_tiles


i = rows("at")
j = cols(64)


@block
def to_rows(x: Tile[f16]):
    y = x                       >> Row[f32]


@transfer
def store(y_rows, at):
    out[at] = y_rows
