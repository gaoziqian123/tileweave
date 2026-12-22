GROUP = 6      # heads per group; a batch holds two groups

ROW = H.layout.row_major()
R64 = H.layout.physical_tile32(zip=2, tile_order="row", byte_row_stride=4096,
    byte_column_stride=2048, slot_plane_stride=8192, slot_bytes=8192)
R128 = H.layout.physical_tile32(zip=2, tile_order="row", byte_row_stride=8192,
    byte_column_stride=2048, slot_plane_stride=16384, slot_bytes=16384)
S128 = H.layout.physical_tile32(zip=2, tile_order="row", byte_row_stride=8192,
    byte_column_stride=2048, slot_plane_stride=32768, slot_bytes=32768)
B128 = H.layout.physical_tile32(zip=2, tile_order="column", byte_row_stride=2048,
    byte_column_stride=8192, slot_plane_stride=32768, slot_bytes=32768)
B64 = H.layout.physical_tile32(zip=2, tile_order="column", byte_row_stride=2048,
    byte_column_stride=4096, slot_plane_stride=16384, slot_bytes=16384)
# K^T [d][t] as column-order weight tiles (same bytes as the inner-transposed
# row-order KT tiles of k [t][d] used with transpose_rhs in the original).
W64 = H.layout.physical_tile32(zip=2, tile_order="column", byte_row_stride=2048,
    byte_column_stride=8192, slot_plane_stride=16384, slot_bytes=16384)
ONE = H.layout.physical_tile32(zip=2, tile_order="row", byte_row_stride=2048,
    byte_column_stride=2048, slot_plane_stride=2048, slot_bytes=2048)
DT = H.layout.physical_tile32(zip=2, tile_order="row", byte_row_stride=4096,
    byte_column_stride=2048, slot_plane_stride=16384, slot_bytes=16384)


@H.inline
def half(x):
    return H.cast(x, "float16", numeric="qf32_convert")


@H.inline
def hf_sub(a, b):
    return H.sub(a, b, numeric="native_f16")


@H.inline
def prefix(v, carry):
    v = v + H.shift_lanes(v, 1)
    v = v + H.shift_lanes(v, 2)
    v = v + H.shift_lanes(v, 4)
    v = v + H.shift_lanes(v, 8)
    v = v + H.shift_lanes(v, 16)
    return v + carry
