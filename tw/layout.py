"""Physical HMX tile layouts (design 5.2): strides as a function of the logical plane
(rows R, columns C) and the tile order.  Formula taken from the handwritten kernels
(fa_prefill 6 layouts, gdn_prefill 9, mamba2_prefill 5); tests/test_layout.py checks all 20.
Works on ints or on H expression text."""
from __future__ import annotations

TILE_BYTES = 2048          # one 32x32 FP16 tile


def _mul(a, b):
    if isinstance(a, int) and isinstance(b, int):
        return a * b
    return f"{_atom(a)} * {_atom(b)}"


def _tiles(n):
    return n // 32 if isinstance(n, int) else f"{_atom(n)} // 32"


def _atom(x):
    text = str(x)
    return text if text.replace("_", "").isalnum() else f"({text})"


def as_value(text):
    return int(text) if isinstance(text, str) and text.isdigit() else text


def strides(order, rows, cols):
    """(byte_row_stride, byte_column_stride, plane bytes) of one slot plane."""
    rows, cols = as_value(rows), as_value(cols)
    if order == "row":
        row = _mul(_tiles(cols), TILE_BYTES)
        return row, TILE_BYTES, _mul(_tiles(rows), row)
    if order == "column":
        column = _mul(_tiles(rows), TILE_BYTES)
        return TILE_BYTES, column, _mul(_tiles(cols), column)
    raise ValueError(f"tile order {order!r}")


def constructor(h, spec, rows, cols):
    """H source of the physical layout of a buffer whose last two axes are (rows, cols)."""
    row, column, plane = strides(spec["order"], rows, cols)
    fields = ["zip=2", f'tile_order="{spec["order"]}"']
    if spec.get("inner_transpose"):
        fields.append("inner_transpose=True")
    fields += [f"byte_row_stride={row}", f"byte_column_stride={column}", f"slot_plane_stride={plane}", f"slot_bytes={plane}"]
    if spec.get("padded"):
        fields.append(f"padded_rows={rows}")
    return f"{h}.layout.physical_tile32({', '.join(fields)})"
