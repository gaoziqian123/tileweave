"""The layout formula against the 20 handwritten physical_tile32 instances.
(rows, cols) are the last two axes of a buffer annotated with that layout in the
handwritten kernel; the three numbers are what the handwritten layout states."""
from tw.layout import strides

# name: (order, rows, cols, byte_row_stride, byte_column_stride, slot_plane_stride)
GDN = dict(   # gdn_prefill/kernel.py:9-27, shapes from :326-352
    R64=("row", 64, 64, 4096, 2048, 8192), R128=("row", 64, 128, 8192, 2048, 16384),
    S128=("row", 128, 128, 8192, 2048, 32768), B128=("column", 128, 128, 2048, 8192, 32768),
    B64=("column", 64, 128, 2048, 4096, 16384), KT=("row", 64, 128, 8192, 2048, 16384),
    ONE=("row", 32, 32, 2048, 2048, 2048), DT=("row", 128, 64, 4096, 2048, 16384),
    ONE_B=("column", 32, 32, 2048, 2048, 2048))
MAMBA2 = dict(   # mamba2_prefill/kernel.py:44-54, shapes from :272-279
    A128=("row", 64, 128, 8192, 2048, 16384), A64=("row", 64, 64, 4096, 2048, 8192),
    AT=("row", 128, 64, 4096, 2048, 16384), W128=("column", 128, 64, 2048, 8192, 16384),
    W64=("column", 64, 64, 2048, 4096, 8192))


def fa(BR, BC):   # fa_prefill/kernel.py:230-237, written as in the source
    padded_rows = (BR * 4 + 31) // 32 * 32
    return dict(
        Q32=("row", padded_rows, 128, 8192, 2048, padded_rows * 256),
        K32=("row", BC, 128, 8192, 2048, BC * 256),
        V32=("column", BC, 128, 2048, BC * 64, BC * 256),
        S32=("row", padded_rows, BC, BC * 64, 2048, padded_rows * BC * 2),
        O32=("column", padded_rows, 128, 2048, padded_rows * 64, padded_rows * 256),
        O_ROW32=("row", padded_rows, 128, 8192, 2048, padded_rows * 256))


def test_all_instances():
    checked = 0
    tables = [GDN, MAMBA2] + [fa(BR, BC) for BR, BC in ((192, 320), (32, 64), (480, 128), (200, 960))]
    for table in tables:
        for name, (order, rows, cols, row, column, plane) in table.items():
            assert strides(order, rows, cols) == (row, column, plane), name
            checked += 1
    assert len(GDN) + len(MAMBA2) + 6 == 20
    return checked


def test_symbolic_form_agrees():
    env = dict(BC=320, R=768)
    row, column, plane = strides("row", "R", "BC")
    assert (eval(str(row), env), column, eval(str(plane), env)) == strides("row", 768, 320)


if __name__ == "__main__":
    print("ok test_all_instances", test_all_instances(), "checks")
    test_symbolic_form_agrees()
    print("ok test_symbolic_form_agrees")
