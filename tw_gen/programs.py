"""Surroundings of one call of a block for the host check: buffers and one dispatch.  Sizes that a kernel knows only at run time are run-time parameters here."""
HEAD = '''from __future__ import annotations

from tilelang.hexagon import language as H

ROW = H.layout.row_major()


'''
SIX = "H.layout.physical_tile32(zip=2, tile_order=\"{}\", byte_row_stride={}, byte_column_stride={}, slot_plane_stride=top * {} * 2, slot_bytes=top * {} * 2, padded_rows=top)"
ONLINE = f'''

@H.prim_func
def program(d: H.Tensor, rows: int, kv_rows: int, top=352, BC=320, gqa=4, workers=6):
    H.annotate_layout({{d: ROW}})
    S32 = {SIX.format("row", "BC * 64", "2048", "BC", "BC")}
    scores = H.alloc_vtcm((top, BC), "float16")
    probs = H.alloc_vtcm((top, BC), "float16")
    rescale = H.alloc_vtcm((top // 32, 32, 32), "float16")
    maxima = H.alloc_vtcm((H.align_up(top, 64),), "float32")
    sums = H.alloc_vtcm((H.align_up(top, 64),), "float32")
    scratch = H.alloc_vtcm((workers, 4, H.align_up(BC, 128)), "float16")
    mask = H.alloc_vtcm((top // gqa, BC + 64), "float16")
    H.annotate_layout({{scores: S32, probs: S32, mask: ROW}})
    @CALL@
'''
TEST = {
    "softmax": ONLINE.replace("@CALL@", "H.work_run(softmax_worker, workers, scores, probs, maxima, sums, rescale, mask[:, 64:64 + BC], scratch, rows, kv_rows, BC, gqa)"),
    "softmax_absent": ONLINE.replace("@CALL@", "H.work_run(softmax_worker, workers, scores, probs, maxima, sums, rescale, None, scratch, rows, kv_rows, BC, gqa)"),
    "softmax_nomask": ONLINE.replace("@CALL@", "H.work_run(softmax_nomask, workers, scores, probs, maxima, sums, rescale, scratch, rows, kv_rows, BC)"),
    "layout_q": f'''

@H.prim_func
def program(d: H.Tensor, q_rows: int, unused: int, BR=48, gqa=4, workers=6):
    top = H.align_up(BR * gqa, 32)
    H.annotate_layout({{d: ROW}})
    raw = H.alloc_vtcm((gqa, BR, 128), "float16")
    packed = H.alloc_vtcm((top, 128), "float16")
    L = {SIX.format("row", "128 * 64", "2048", "128", "128")}
    H.work_run(prepare_q, workers, raw, packed, q_rows, L, gqa)
''', "layout_v": f'''

@H.prim_func
def program(d: H.Tensor, kv_rows: int, unused: int, top=192, workers=6):
    H.annotate_layout({{d: ROW}})
    raw = H.alloc_vtcm((top, 128), "float16")
    tiles = H.alloc_vtcm((top, 128), "float16")
    L = {SIX.format("column", "2048", "top * 64", "128", "128")}
    H.work_run(prepare_v, workers, raw, tiles, kv_rows, L)
''', "convert_out": f'''

@H.prim_func
def program(d: H.Tensor, tokens: int, unused: int, BR=48, gqa=4, workers=6):
    top = H.align_up(BR * gqa, 32)
    H.annotate_layout({{d: ROW}})
    src = H.alloc_vtcm((top, 128), "float16")
    dst = H.alloc_vtcm((gqa, BR, 128), "float32")
    L = {SIX.format("row", "128 * 64", "2048", "128", "128")}
    H.annotate_layout({{src: L}})
    H.work_run(store_output, workers, src, dst, tokens, gqa)
''', "norm_out": f'''

@H.prim_func
def program(d: H.Tensor, rows: int, first_row: int, top=96, cols=128, workers=6):
    H.annotate_layout({{d: ROW}})
    acc = H.alloc_vtcm((top, cols), "float16")
    sums = H.alloc_vtcm((H.align_up(top, 64),), "float32")
    L = {SIX.format("row", "cols * 64", "2048", "cols", "cols")}
    H.annotate_layout({{acc: L}})
    H.work_run(norm_out, workers, acc, sums, d, first_row, rows, cols)
''', "gdn_gate": f'''

@H.prim_func
def program(d: H.Tensor, rows: int, unused: int, top=64, workers=6):
    H.annotate_layout({{d: ROW}})
    v = H.alloc_vtcm((top, 128), "float32")
    ks = H.alloc_vtcm((top, 128), "float16")
    beta = H.alloc_vtcm((H.align_up(top, 64),), "float32")
    vp = H.alloc_vtcm((top, 128), "float16")
    H.annotate_layout({{v: ROW, beta: ROW, ks: {SIX.format("row", "128 * 64", "2048", "128", "128")}, vp: {SIX.format("column", "2048", "top * 64", "128", "128")}}})
    H.work_run(gdn_gate, workers, v, ks, beta, vp, rows)
''', "gdn_decay": f'''

@H.prim_func
def program(d: H.Tensor, rows: int, unused: int, top=64, workers=6):
    H.annotate_layout({{d: ROW}})
    qk = H.alloc_vtcm((top, 64), "float16")
    decay = H.alloc_vtcm((top, 64), "float16")
    a = H.alloc_vtcm((top, 64), "float16")
    L = {SIX.format("row", "64 * 64", "2048", "64", "64")}
    H.annotate_layout({{decay: ROW, qk: L, a: L}})
    H.work_run(gdn_decay, workers, qk, decay, a, rows)
'''}
