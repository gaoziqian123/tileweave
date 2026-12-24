"""Made-up formulas for the rule `stream` of tw_kernel/derived.py (tests/test_stream.py): none of them belongs to an operator of examples/."""
from lang import *  # noqa: F401,F403

i = rows()
j = cols(128)


@block
def s_poly(x: Row[f32]):                      # float32 rows -> float32 rows, arithmetic
    y = x * x + 0.5 * x - 1.0   >> Row[f32]


j = cols(320)


@block
def s_exp(x: Row[f16]):                       # float16 rows -> float16 rows, wider
    y = exp2(max(min(x, 0), -20.0)) >> Row[f16]


j = cols(256)


@block
def s_affine(x: Row[f16]):                    # float16 rows -> float32 rows
    y = f32(x) * 3.0 + 1.0     >> Row[f32]


j = cols(64)


@block
def s_center(x: Row[f32]):                    # every row minus its own sum: a reduction along the columns only
    s = sum_j(x)
    y = x - s                   >> Row[f32]


j = cols(192)


@block
def s_square(x: Row[f32]):                    # float32 rows -> float16 tiles, arithmetic
    y = max(x, 0) * 0.25        >> Tile[f16].pad(rows=None)


j = cols(96)


@block
def s_halfwide(x: Row[f16]):                  # a width that is no multiple of 64
    y = x                       >> Tile[f16].pad(rows=None)


# ---- must be refused
j = cols(64)


@block
def r_state(x: Row[f32], m: State[Vec[f32]] = 0):
    m = max(m, max_j(x))


@block
def r_sum_i(x: Row[f32]):
    y = sum_i(x)                >> Row[f32, None]


@block
def r_cumsum(x: Row[f32]):
    y = cumsum_i(sum_j(x))      >> Vec[f32]


@block
def r_other_row(x: Row[f16, i // 4]):
    y = x                       >> Tile[f16]


@block
def r_row_number(x: Row[f32]):
    y = where(i > j, x, 0)      >> Row[f32]


@block
def r_two_inputs(x: Row[f32], z: Row[f32]):
    y = x * z                   >> Row[f32]


@block
def r_pad(x: Row[f16]):
    y = x                       >> Tile[f16].pad(rows=0)


@block
def r_transposed(x: Row[f16].T):
    y = x                       >> Tile[f16].pad(rows=None)
