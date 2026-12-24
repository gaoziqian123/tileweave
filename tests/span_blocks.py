"""Made-up conditions per column for the rule `span` of tw_kernel/derived.py (tests/test_span.py): none of them belongs to an operator of examples/."""
from lang import *  # noqa: F401,F403

i = rows()
j = cols(64)


@block
def c_energy(x: Row[f32]):                       # columns with some energy
    mark = where(sum_i(x * x) > 10, 1, 0)      >> Row[f16, None]


@block
def c_ahead(x: Row[f16], y: Row[f16]):           # columns where x is above y in some row
    mark = where(max_i(x - y) > 0, 1, 0)       >> Row[f16, None]


@block
def c_weighted(x: Row[f32], w: Vec[f32]):        # a weight per row
    mark = where(sum_i(w * x) > 2, 1, 0)       >> Row[f16, None]


@block
def c_limit(x: Row[f16], t: Row[f16, None]):     # a limit per column
    mark = where(t > max_i(x), 1, 0)           >> Row[f16, None]


# ---- must be refused
@block
def r_not_flag(x: Row[f16]):                     # not 0 / 1
    mark = max_i(x)                            >> Row[f16, None]


@block
def r_column_number(x: Row[f16]):                # uses the number of the column, which is not known inside a group
    mark = where(i > j, x, 0)                  >> Row[f16]


@block
def r_row_sum(x: Row[f32]):                      # columns that depend on each other
    s = sum_j(x)
    mark = where(x > s, 1, 0)                  >> Row[f16]


@block
def r_per_row(x: Row[f16]):                      # a flag per row and column
    mark = where(x > 0, 1, 0)                  >> Row[f16]


j = cols(128)


@block
def r_width(x: Row[f16]):                        # not written for one group
    mark = where(max_i(x) > 0, 1, 0)           >> Row[f16, None]
