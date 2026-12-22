"""Surroundings of one block: a test program for the simulator and a timing program for the phone, per block.  The block itself is not in here.
Source file of a program = HEAD + code of the block + one of the two texts."""
HEAD = '''from __future__ import annotations

from tilelang.hexagon import language as H

ROW = H.layout.row_major()


'''
# ---- test programs.  The harness (harness.c) puts the inputs into the buffers when they are allocated and before every call of the block, and reads all of them back
# after every call; so these programs contain no transfers and no conversions.  Loops as in a kernel: the last block of rows / columns may be short.
# A block of the main thread has no worker of its own: in the test program one thread calls it, because the harness hooks in where workers start.
TEST = {"find_range": '''

@H.worker
def on_one_thread(tid, nworkers, mask_rows, kv_range, rows, S):
    find_range(mask_rows, kv_range, rows, S)


@H.prim_func
def program(d: H.Tensor, M=83, S=200, BR=32, workers=6):
    H.annotate_layout({d: ROW})
    mask_rows = H.alloc_vtcm((BR, H.align_up(S, 64)), "float16")
    kv_range = H.alloc_vtcm((32,), "int32")
    H.annotate_layout({mask_rows: ROW, kv_range: ROW})
    for start in H.serial(0, M, BR):
        H.work_run(on_one_thread, 1, mask_rows, kv_range, H.min(BR, M - start), S)
    H.drain()
''', "softmax_nomask": '''

@H.prim_func
def program(d: H.Tensor, M=83, N=256, BR=96, BC=128, workers=6):
    H.annotate_layout({d: ROW})
    top = (BR + 31) // 32 * 32
    S32 = H.layout.physical_tile32(zip=2, tile_order="row", byte_row_stride=BC * 64, byte_column_stride=2048, slot_plane_stride=top * BC * 2, slot_bytes=top * BC * 2, padded_rows=top)
    scores = H.alloc_vtcm((2, top, BC), "float16")
    probs = H.alloc_vtcm((2, top, BC), "float16")
    rescale = H.alloc_vtcm((2, top // 32, 32, 32), "float16")
    maxima = H.alloc_vtcm((H.align_up(top, 64),), "float32")
    sums = H.alloc_vtcm((H.align_up(top, 64),), "float32")
    scratch = H.alloc_vtcm((workers, 4, H.align_up(BC, 128)), "float16")
    H.annotate_layout({scores: S32, probs: S32})
    for q_start in H.serial(0, M, BR):
        rows = H.min(BR, M - q_start)
        H.fill(maxima, -10000.0)
        H.fill(sums, 0.0)
        for kv_start in H.serial(0, N, BC):
            kv_rows = H.min(BC, N - kv_start)
            s = kv_start // BC % 2
            H.work_run(softmax_nomask, workers, scores[s], probs[s], maxima, sums, rescale[s], scratch, rows, kv_rows, BC)
    H.drain()
''', "norm_out": '''

@H.prim_func
def program(d: H.Tensor, M=83, N=128, BR=96, cols=128, workers=6):
    H.annotate_layout({d: ROW})
    top = (BR + 31) // 32 * 32
    A32 = H.layout.physical_tile32(zip=2, tile_order="row", byte_row_stride=cols * 64, byte_column_stride=2048, slot_plane_stride=top * cols * 2, slot_bytes=top * cols * 2, padded_rows=top)
    acc = H.alloc_vtcm((top, cols), "float16")
    sums = H.alloc_vtcm((H.align_up(top, 64),), "float32")
    H.annotate_layout({acc: A32})
    for start in H.serial(0, M, BR):
        rows = H.min(BR, M - start)
        H.work_run(norm_out, workers, acc, sums, d, start, rows, cols)
    H.drain()
'''}
# ---- timing programs, after cal_softmax and cal_store of dev-hw-calib-20261215/programs: everything outside the loop over reps is the same for every reps,
# so the cost of one run of the block is the slope over reps.  Interface and measuring protocol: entries_hw.py there.
TIME = {"find_range": '''

@H.prim_func
def program(a: H.Tensor, b: H.Tensor, c: H.Tensor, y: H.Tensor, z: H.Tensor, reps: int, rows=192, S=1024, first=0, last=0, workers=6):
    """every row of the mask is open in the columns [first, last) and closed elsewhere; the block runs on the main thread, so there is no fork and join"""
    H.annotate_layout({a: ROW, b: ROW, c: ROW, y: ROW, z: ROW})
    mask_rows = H.alloc_vtcm((rows, H.align_up(S, 64)), "float16")
    kv_range = H.alloc_vtcm((2, 32), "int32")
    H.annotate_layout({mask_rows: ROW, kv_range: ROW})
    H.fill(mask_rows, -65504.0)
    if last > first:
        H.fill(mask_rows[:, first:last], 0.0)
    for r in H.serial(reps):
        find_range(mask_rows, kv_range[r % 2], rows, S)
    for i in H.serial(32):
        y[0, i] = 1.0
        z[0, i] = 1.0
    y[0, 0] = H.scalar_cast(kv_range[0, 0] + 1, "float32")
    y[0, 1] = H.scalar_cast(kv_range[0, 1] + 1, "float32")
    H.drain()
''', "softmax_nomask": '''

@H.worker
def cal_to_tiles(tid, nworkers, raw, tiles, rows, layout):
    for p in H.serial(tid, rows // 2, nworkers):
        H.convert_layout(raw[2 * p:2 * p + 2, :], tiles[2 * p:2 * p + 2, :], layout=layout, valid_rows=2, fill=0)


@H.worker
def cal_from_tiles(tid, nworkers, tiles, y, rows, cols):
    for p in H.serial(tid, rows // 2, nworkers):
        for c in H.serial(0, cols, 32):
            H.copy(dst=y[2 * p:2 * p + 2, c:c + 32], src=tiles[2 * p:2 * p + 2, c:c + 32], cast="float32", numeric="unpack_pair_f16_f32")


@H.prim_func
def program(a: H.Tensor, b: H.Tensor, c: H.Tensor, y: H.Tensor, z: H.Tensor, reps: int, rows=384, BC=512, workers=6):
    H.annotate_layout({a: ROW, b: ROW, c: ROW, y: ROW, z: ROW})
    top = (rows + 31) // 32 * 32
    S32 = H.layout.physical_tile32(zip=2, tile_order="row", byte_row_stride=BC * 64, byte_column_stride=2048, slot_plane_stride=top * BC * 2, slot_bytes=top * BC * 2, padded_rows=top)
    scores = H.alloc_vtcm((2, top, BC), "float16")
    probs = H.alloc_vtcm((2, top, BC), "float16")
    rescale = H.alloc_vtcm((2, top // 32, 32, 32), "float16")
    maxima = H.alloc_vtcm((H.align_up(top, 64),), "float32")
    sums = H.alloc_vtcm((H.align_up(top, 64),), "float32")
    scratch = H.alloc_vtcm((workers, 4, H.align_up(BC, 128)), "float16")
    H.annotate_layout({scores: S32, probs: S32})
    H.fill(rescale, 0)
    H.fill(probs, 0)
    for s in H.serial(2):
        H.work_run(cal_to_tiles, workers, a, scores[s], top, S32)
    H.fill(maxima, -10000.0)
    H.fill(sums, 0.0)
    for r in H.serial(reps):
        H.work_run(softmax_nomask, workers, scores[r % 2], probs[r % 2], maxima, sums, rescale[r % 2], scratch, rows, BC, BC)
    H.work_run(cal_from_tiles, workers, probs[0], y, top, BC)
    H.dma_submit(dst=z, src=rescale[0])
    H.drain()
''', "norm_out": '''

@H.worker
def cal_to_tiles(tid, nworkers, raw, tiles, rows, layout):
    for p in H.serial(tid, rows // 2, nworkers):
        H.convert_layout(raw[2 * p:2 * p + 2, :], tiles[2 * p:2 * p + 2, :], layout=layout, valid_rows=2, fill=0)


@H.worker
def cal_spin(tid, nworkers, cells, n):
    v = H.load_vector(cells[tid, 0:32])
    one = H.broadcast(1.0, "float32", shape=(32,))
    for i in H.serial(n):
        v = H.max(v * one, one)
    H.store_vector(cells[tid, 0:32], v)


@H.prim_func
def program(a: H.Tensor, b: H.Tensor, c: H.Tensor, y: H.Tensor, z: H.Tensor, reps: int, rows=384, cols=128, passes=1, busy=4000, run=1, workers=6):
    """every repetition writes another part of y (16 MiB in all), then other vector work while the write-back of the caches goes on; run=0: only that other work"""
    H.annotate_layout({a: ROW, b: ROW, c: ROW, y: ROW, z: ROW})
    top = (rows + 31) // 32 * 32
    A32 = H.layout.physical_tile32(zip=2, tile_order="row", byte_row_stride=cols * 64, byte_column_stride=2048, slot_plane_stride=top * cols * 2, slot_bytes=top * cols * 2, padded_rows=top)
    acc = H.alloc_vtcm((top, cols), "float16")
    sums = H.alloc_vtcm((H.align_up(top, 64),), "float32")
    cells = H.alloc_vtcm((8, 32), "float32")
    H.annotate_layout({acc: A32})
    H.fill(cells, 0.0)
    H.fill(sums, 3.0)
    H.work_run(cal_to_tiles, workers, a, acc, top, A32)
    for r in H.serial(reps):
        if run == 1:
            H.work_run(norm_out, workers, acc, sums, y, r % passes * rows, rows, cols)
        H.work_run(cal_spin, workers, cells, busy)
    H.drain()
'''}
