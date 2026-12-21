"""Phone programs of the online softmax variants: one program per (variant, BC), many points (rows, kv_rows) per program; rows and kv_rows are run-time values as in the kernel.
Program shell, points and tables; the block sources come from the derived space (tileweave/tw_derive space.py / bench_derived.py fa, which calls one() and table()).
bench.py table <work dir> <dropped names,..|->     table again without some variants"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import check_host as C

TOPS = {512: 1024, 960: 768}
GQA, THREADS = 4, 6
FIT = [(768, 512, 512), (384, 512, 512), (64, 512, 512), (384, 960, 960), (1024, 128, 512), (1024, 320, 512), (1024, 448, 512), (384, 96, 512), (1024, 96, 512), (768, 640, 960), (768, 900, 960), (384, 832, 960)]
EVAL = [(1024, 512, 512), (768, 960, 960), (384, 704, 960), (1024, 256, 512), (1024, 100, 512), (768, 333, 960), (256, 512, 512), (100, 960, 960)]
PROGRAM = '''

@H.worker
def bench_in(tid, nworkers, raw, tiles, rows, layout):
    for p in H.serial(tid, rows // 2, nworkers):
        H.convert_layout(raw[2 * p:2 * p + 2, :], tiles[2 * p:2 * p + 2, :], layout=layout, valid_rows=2, fill=0)


@H.worker
def bench_out(tid, nworkers, tiles, y, rows, cols):
    for p in H.serial(tid, rows // 2, nworkers):
        for c in H.serial(0, cols, 32):
            H.copy(dst=y[2 * p:2 * p + 2, c:c + 32], src=tiles[2 * p:2 * p + 2, c:c + 32], cast="float32", numeric="unpack_pair_f16_f32")


@H.prim_func
def tw_block_program(a: H.Tensor, b: H.Tensor, c: H.Tensor, y: H.Tensor, z: H.Tensor, reps: int, rows: int, kv_rows: int, top=1024, BC=512, gqa=4, workers=6):
    H.annotate_layout({a: ROW, b: ROW, c: ROW, y: ROW, z: ROW})
    S32 = H.layout.physical_tile32(zip=2, tile_order="row", byte_row_stride=BC * 64, byte_column_stride=2048, slot_plane_stride=top * BC * 2, slot_bytes=top * BC * 2, padded_rows=top)
    scores = H.alloc_vtcm((2, top, BC), "float16")
    probs = H.alloc_vtcm((2, top, BC), "float16")
    rescale = H.alloc_vtcm((2, top // 32, 32, 32), "float16")
    maxima = H.alloc_vtcm((H.align_up(top, 64),), "float32")
    sums = H.alloc_vtcm((H.align_up(top, 64),), "float32")
    scratch = H.alloc_vtcm((workers, 4, H.align_up(BC, 128)), "float16")
    mask = H.alloc_vtcm((1, top // gqa, BC), "float16")
    H.annotate_layout({scores: S32, probs: S32})
    H.fill(rescale, 0)
    H.fill(probs, 7)
    for s in H.serial(2):
        H.work_run(bench_in, workers, a[s], scores[s], top, S32)
    H.wait_dma(H.dma_submit(dst=mask[0, :, :], src=b))
    H.fill(maxima, -10000.0)
    H.fill(sums, 0.0)
    for r in H.serial(reps):
        H.work_run(softmax_worker, workers, scores[r % 2], probs[r % 2], maxima, sums, rescale[r % 2], mask[0], scratch, rows, kv_rows, BC, gqa)
    H.work_run(bench_out, workers, probs[(reps - 1) % 2], y, top, BC)
    for i in H.serial(top):
        z[0, i] = maxima[i]
        z[1, i] = sums[i]
        d = i % 32
        z[2, i] = H.scalar_cast(rescale[(reps - 1) % 2, i // 32, d // 2 * 2 + d // 16, (2 * d + d % 2) % 32], "float32")
    H.drain()
'''


def shapes(BC):
    top = TOPS[BC]
    return dict(a=(2, top, BC), b=(top // GQA, BC), c=(8, 8), y=(top, BC), z=(3, top))


def one(job):
    n, BC, text, work = job
    d = Path(work) / f"hextile/{n}-{BC}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "kernel.py").write_text(C.HEAD + text + PROGRAM)
    s = shapes(BC)
    code = (f"import sys, json; sys.path[:0] = {sys.path[:3]!r}; sys.path.insert(0, {str(d)!r}); import kernel as k\n"
            f"k.tw_block_program.compile(output_dir={str(d / 'gen')!r}, tensor_specs={ {k: dict(shape=list(v), dtype='float32' if k in 'yz' else 'float16') for k, v in s.items()}!r}, top={TOPS[BC]}, BC={BC}, gqa={GQA})")
    q = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, cwd=C.TL)
    return n, BC, q.stderr[-400:] if q.returncode else None


def table(work, names):
    """files that the runner is built from"""
    import math
    cal, rows, proto = Path(work) / "cal", [], "self_buffer, self_buffer, self_buffer, self_buffer, self_buffer, int32_t, int32_t, int32_t, self_runtime *, void *, size_t, void *, size_t"
    shutil.rmtree(cal, ignore_errors=True)
    (cal / "src").mkdir(parents=True)
    files = [(n, BC) for n in names for BC in TOPS]
    for n, BC in files:
        shutil.copyfile(Path(work) / f"hextile/{n}-{BC}/gen/generated.c", cal / f"src/{n}_{BC}.c")
    for role, pts in (("f", FIT), ("e", EVAL)):
        for k, (r, kv, BC) in enumerate(pts):
            s = shapes(BC)
            b = ", ".join(str(math.prod(s[x]) * (4 if x in "yz" else 2)) for x in "abcyz")
            rows += [f'  {{"{n}@{role}{k}", cal__{n}_{BC}, {{{b}}}, 1, 5, 0, {s["b"][0]}, {BC}, 2, 4, {r}, {kv}}},\n' for n in names]
    (cal / "list.txt").write_text("".join(f"{n}_{BC}|tw_block_program|noqfp\n" for n, BC in files))
    (cal / "cal_table.c").write_text('#include "cal_core.h"\n' + "".join(f"self_status cal__{n}_{BC}({proto});\n" for n, BC in files) + "const cal_entry cal_table[] = {\n" + "".join(rows) + "};\nconst unsigned cal_count = sizeof(cal_table) / sizeof(cal_table[0]);\n")
    return len(files), len(rows)


if __name__ == "__main__" and sys.argv[1] == "table":
    work = Path(sys.argv[2])
    drop = set(sys.argv[3].split(","))
    print("programs, points:", table(work, [n for n in json.loads((work / "sets.json").read_text())["names"] if n not in drop]))
