# Not an operator: the rows of A times a row m twice, stored by DMA, and the sum of every row.
from __future__ import annotations

from lang import Row, Vec, block, cols, f16, f32, rows, transfer, vector  # noqa: F401
from serial_lang import kernel, steps  # noqa: F401


@kernel
def blend(A, m, C, total):
    s = fetch_m(m)
    for r in steps(NA, "rows"):
        a = fetch_a(A)
        c, total = work(a, s)
        C = store_c(c)


@transfer
def fetch_m(m):
    s = m


@transfer
def fetch_a(A):
    a = A[r]


i = rows()
j = cols(128)


@block
def scale(a: Row[f16], s: Row[f16, None]):
    y = a * s                   >> Row[f16]


@block
def add_rows(y: Row[f16]):
    t = sum_j(y)                >> Vec[f32]


@vector
def work(a, s):
    c = scale(scale(a, s), s)
    total = add_rows(c)


@transfer
def store_c(c):
    C[r] = c
