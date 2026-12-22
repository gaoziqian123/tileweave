"""Local names of a block that are also names of the outer code (generate.apart): every case is compiled as the text is, and after apart(), and runs on the simulator.  No phone.
usage: python -B test_names.py <new output dir>"""
import json
import subprocess
import sys
from pathlib import Path

import test_small as T
from generate import apart

HEAD = 'from __future__ import annotations\n\nfrom tilelang.hexagon import language as H\n\nROWS = H.layout.row_major()\n\n\n'
# the block writes rows + 3 into its output; the outer code keeps 7 in every buffer and scalar and gives them back at the end
OUTER = '''@H.prim_func
def program(d: H.Tensor, n=4):
    H.annotate_layout({d: ROWS})
    result = H.alloc_vtcm((32,), "int32")
    table = H.alloc_vtcm((32,), "float32")
    wide = H.alloc_vtcm((2, 32), "float32")
    H.annotate_layout({result: ROWS, table: ROWS, wide: ROWS})
    H.fill(result, 0)
    H.fill(table, 7.0)
    H.fill(wide, 7.0)
    total = H.scalar("int32", 7)
    for step in H.serial(n):
        add(result, step)
        d[step] = H.scalar_cast(result[0], "float32")
    d[8] = table[31]
    d[9] = wide[1, 31]
    d[10] = H.scalar_cast(total, "float32")
    H.drain()
'''
VECTOR = '''@H.inline
def add(out, rows):
    # {name}: 同名的注释和关键字不改
    {name} = H.vector(shape=(32,), dtype="float32", init=3.0)
    {name} = {name} + H.vector(shape=(32,), dtype="float32", init=0.0)
    out[0] = rows + H.scalar_cast(H.extract({name}, 0), "int32")
'''
CASES = {                                                           # code, what the text as it is gives: wrong, error, right
    "same shape as a buffer": (VECTOR.format(name="table"), "wrong"),
    "other shape than a buffer": (VECTOR.format(name="wide"), "error"),
    "in a helper": ('@H.inline\ndef add(out, rows):\n    add_more(out, rows)\n\n\n' + VECTOR.format(name="table").replace("def add(", "def add_more("), "wrong"),
    "a scalar": ('@H.inline\ndef add(out, rows):\n    total = H.scalar("int32", 0)\n    for k in H.serial(3):\n        total = total + 1\n    out[0] = rows + total\n', "right"),
    "a loop variable": (VECTOR.format(name="step"), None),
    "the name of a function": (VECTOR.format(name="add"), None),
    "no common name": (VECTOR.format(name="mine"), "right")}
WANT = [3, 4, 5, 6, 7, 7, 7]
MAIN = '''#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include GEN_C
self_status self_buffer_alloc(void *base, size_t cap, size_t *next, size_t bytes, self_dtype t, size_t al, self_buffer *o) {
    uintptr_t p = ((uintptr_t)base + *next + al - 1) / al * al; memset(o, 0, sizeof *o); o->data = (void *)p; o->datatype = t; o->bytes = bytes; *next = p + bytes - (uintptr_t)base; return SELF_OK; }
self_status self_runtime_drain(self_runtime *r) { return SELF_OK; }
int main(void) {
    static self_runtime rt; enum { V = 1 << 16 }; char *vtcm = memalign(4096, V), *ddr = memalign(4096, V); float *x = memalign(4096, 256); memset(x, 0, 256);
    rt.vtcm = (uint8_t *)vtcm; rt.vtcm_bytes = V; rt.n_workers = 6; rt.generation = 1; rt.native_work = &rt; rt.native_hmx = &rt; for (unsigned i = 0; i < 6; ++i) { rt.workers[i].runtime = &rt; rt.workers[i].tid = i; rt.workers[i].native_dma = &rt; }
    self_buffer d; memset(&d, 0, sizeof d); d.data = x; d.bytes = 256; d.datatype = SELF_F32;
    printf("status %d\\nVALUES %d %d %d %d %d %d %d\\n", (int)program(d, &rt, ddr, V, vtcm, V), (int)x[0], (int)x[1], (int)x[2], (int)x[3], (int)x[8], (int)x[9], (int)x[10]); return 0; }
'''


def result(d, text):
    d.mkdir(parents=True)
    (d / "kernel.py").write_text(HEAD + text.rstrip() + "\n\n\n" + OUTER)
    (d / "kernel.json").write_text(json.dumps(dict(entry="program", tensor_specs=dict(d=dict(shape=[64], dtype="float32")))))
    (d / "main.c").write_text(MAIN)
    try:
        T.sh([sys.executable, "-B", T.HERE / "build.py", d / "kernel.py", d / "gen"], d / "gen.log", env=T.ENV, cwd=T.TL)
    except RuntimeError as e:
        return "error", str(e).splitlines()[-1][-90:]
    T.sh([T.T / "hexagon-clang", *T.FLAGS, "-DSELF_HVX_INLINE_PRIMITIVES", f'-DGEN_C="{d}/gen/generated.c"', d / "main.c", "-o", d / "sim.elf", "-Wl,--gc-sections", "-lm", "-lhexagon"], d / "cc.log")
    T.sh([T.T / "hexagon-sim", "--mv81", "--quiet", d / "sim.elf"], d / "sim.log", timeout=100)
    log = (d / "sim.log").read_text()
    got = [int(x) for x in log[log.index("VALUES") + 6:].split()[:7]] if "status 0" in log else log[-200:]
    return "right" if got == WANT else "wrong", got


if __name__ == "__main__":
    out, bad = Path(sys.argv[1]).resolve(), 0
    for n, (text, was) in CASES.items():
        d, new = out / n.replace(" ", "-"), apart({"add": text}, HEAD + OUTER)["add"]
        a, b = result(d / "as-it-is", text), result(d / "apart", new)
        good = b[0] == "right" and was in (None, a[0]) and (n != "no common name" or new == text)
        bad += not good
        print("通过" if good else "失败", n, "| 原样：", *a, "| 改名后：", *b)
    print("全部通过" if not bad else f"{bad} 项不通过")
    sys.exit(bool(bad))
