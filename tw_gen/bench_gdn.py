"""Phone programs of the GDN p3 block (gdn_gate + gdn_decay): one program per variant, 6 threads, every thread its own head as in the kernel, 64 rows (one chunk).
The block is called with tid = 0, nworkers = 1 on the slices of its head (the kernel's form).  Buffers in on-chip memory, layouts of gdn_prefill_v3/kernel_m6.py, two slots in turn.
   bench_gdn.py gen <work dir> <sources.json> <names..>      HexTile -> C, cal/ (list.txt, cal_table.c, src/)
names: G_<gate variant>  D_<decay variant>  G_existing  D_existing  P3_existing  P3_<gate variant>+<decay variant>  F_<fused name>
sources.json: the derived space's sources (tileweave/tw_derive space.py: {gdn_gate: {name: text}, gdn_decay: .., gdn_p3_fused: ..}); the block sources are
not enumerated here (2026-12-20: rule enumeration removed)."""
import json
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import check_host as C
from existing import GDN_DECAY, GDN_GATE, GDN_P3

HEADS, ROWS = 6, 64
SIZES = dict(a=(2, HEADS, ROWS, 256), b=(2, HEADS, ROWS, 128), c=(2, HEADS, ROWS), y=(HEADS, ROWS, 192), z=(3, 64))
MODE = {"G": -1, "D": -2, "P3": -3, "F": -3}                           # F_<gate>+<decay>: the fused p3 (R24)                                    # outputs that the runner checks: vp, a, both
PROGRAM = '''

R128 = H.layout.physical_tile32(zip=2, tile_order="row", byte_row_stride=8192, byte_column_stride=2048, slot_plane_stride=16384, slot_bytes=16384)
R64 = H.layout.physical_tile32(zip=2, tile_order="row", byte_row_stride=4096, byte_column_stride=2048, slot_plane_stride=8192, slot_bytes=8192)
B64 = H.layout.physical_tile32(zip=2, tile_order="column", byte_row_stride=2048, byte_column_stride=4096, slot_plane_stride=16384, slot_bytes=16384)


@H.worker
def gdn_in(tid, nworkers, a, b, c, ks, v, beta, qk, decay):
    for s in H.serial(2):
        for p in H.serial(32):
            H.convert_layout(a[s, tid, 2 * p:2 * p + 2, 0:128], ks[s, tid, 2 * p:2 * p + 2, 0:128], layout=R128, valid_rows=2, fill=0)
            H.convert_layout(b[s, tid, 2 * p:2 * p + 2, 0:64], qk[s, tid, 2 * p:2 * p + 2, 0:64], layout=R64, valid_rows=2, fill=0)
        for r in H.serial(64):
            H.store_vector(v[s, tid, r, 0:64], H.cast(H.load_vector(a[s, tid, r, 128:192]), "float32"))
            H.store_vector(v[s, tid, r, 64:128], H.cast(H.load_vector(a[s, tid, r, 192:256]), "float32"))
            H.store_vector(decay[s, tid, r, 0:64], H.load_vector(b[s, tid, r, 64:128]))
        H.store_vector(beta[s, tid, 0:64], H.cast(H.load_vector(c[s, tid, 0:64]), "float32"))


@H.worker
def gdn_out(tid, nworkers, vp, at, y, s):
    for p in H.serial(32):
        for k in H.serial(0, 128, 32):
            H.copy(dst=y[tid, 2 * p:2 * p + 2, k:k + 32], src=vp[s, tid, 2 * p:2 * p + 2, k:k + 32], cast="float32", numeric="unpack_pair_f16_f32")
        for k in H.serial(0, 64, 32):
            H.copy(dst=y[tid, 2 * p:2 * p + 2, 128 + k:160 + k], src=at[s, tid, 2 * p:2 * p + 2, k:k + 32], cast="float32", numeric="unpack_pair_f16_f32")


@H.worker
def gdn_block(tid, nworkers, ks, v, beta, qk, decay, vp, at, reps):
    for r in H.serial(reps):
        s = r % 2
@CALLS@


@H.prim_func
def tw_block_program(a: H.Tensor, b: H.Tensor, c: H.Tensor, y: H.Tensor, z: H.Tensor, reps: int, rows: int, kv_rows: int, workers=6):
    H.annotate_layout({a: ROW, b: ROW, c: ROW, y: ROW, z: ROW})
    ks = H.alloc_vtcm((2, 6, 64, 128), "float16")
    v = H.alloc_vtcm((2, 6, 64, 128), "float32")
    beta = H.alloc_vtcm((2, 6, 64), "float32")
    qk = H.alloc_vtcm((2, 6, 64, 64), "float16")
    decay = H.alloc_vtcm((2, 6, 64, 64), "float16")
    vp = H.alloc_vtcm((2, 6, 64, 128), "float16")
    at = H.alloc_vtcm((2, 6, 64, 64), "float16")
    H.annotate_layout({v: ROW, beta: ROW, decay: ROW, ks: R128, qk: R64, at: R64, vp: B64})
    H.fill(vp, 0)
    H.fill(at, 0)
    H.work_run(gdn_in, workers, a, b, c, ks, v, beta, qk, decay)
    H.work_run(gdn_block, workers, ks, v, beta, qk, decay, vp, at, reps)
    H.work_run(gdn_out, workers, vp, at, y, (reps - 1) % 2)
    H.drain()
'''
GATE = "        gdn_gate_w1(0, 1, v[s, tid], ks[s, tid], beta[s, tid], vp[s, tid], 64)"
DECAY = "        gdn_decay_w1(0, 1, qk[s, tid], decay[s, tid], at[s, tid], 64)"


def source(name, blocks=None):
    """HexTile text of one program; blocks: {gdn_gate | gdn_decay | gdn_p3_fused: {variant name: source}} of the derived space (not needed for *_existing)"""
    kind, rest = name.split("_", 1)
    if rest == "existing":
        text, calls = {"G": GDN_GATE, "D": GDN_DECAY, "P3": GDN_P3}[kind], {"G": "        gdn_gate_existing(v[s, tid], ks[s, tid], beta[s, tid], vp[s, tid])",
                                                                             "D": "        gdn_decay_existing(qk[s, tid], decay[s, tid], at[s, tid])",
                                                                             "P3": "        gdn_p3_existing(v[s, tid], ks[s, tid], beta[s, tid], vp[s, tid], qk[s, tid], decay[s, tid], at[s, tid])"}[kind]
    elif kind == "F":
        text = blocks["gdn_p3_fused"][rest] + "\n\n"
        text = re.sub(r"@H\.worker\n.*?(?=\n\n|\Z)", "", text, flags=re.S)
        calls = "        gdn_p3_w1(0, 1, v[s, tid], ks[s, tid], beta[s, tid], vp[s, tid], 64, qk[s, tid], decay[s, tid], at[s, tid])"
    else:
        g, _, d = rest.partition("+")
        parts = dict(G=[("gdn_gate", rest, GATE)], D=[("gdn_decay", rest, DECAY)], P3=[("gdn_gate", g, GATE), ("gdn_decay", d, DECAY)])[kind]
        text, calls = "", []
        for prob, var, call in parts:
            text += blocks[prob][var] + "\n\n"
            calls.append(call)
        calls = "\n".join(calls)
    return C.HEAD + text + PROGRAM.replace("@CALLS@", calls)


def one(job):
    n, work, blocks = job
    d = Path(work) / f"hextile/{n}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "kernel.py").write_text(source(n, blocks))
    code = (f"import sys; sys.path[:0] = {sys.path[:3]!r}; sys.path.insert(0, {str(d)!r}); import kernel as k\n"
            f"k.tw_block_program.compile(output_dir={str(d / 'gen')!r}, tensor_specs={ {k: dict(shape=list(v), dtype='float32' if k in 'yz' else 'float16') for k, v in SIZES.items()}!r})")
    q = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, cwd=C.TL)
    return n, q.stderr[-600:] if q.returncode else None


def safe(n): return n.replace("+", "__")


def table(work, names):
    import math
    cal, proto = Path(work) / "cal", "self_buffer, self_buffer, self_buffer, self_buffer, self_buffer, int32_t, int32_t, int32_t, self_runtime *, void *, size_t, void *, size_t"
    shutil.rmtree(cal, ignore_errors=True)
    (cal / "src").mkdir(parents=True)
    for n in names:
        shutil.copyfile(Path(work) / f"hextile/{n}/gen/generated.c", cal / f"src/{safe(n)}.c")
    b = ", ".join(str(math.prod(SIZES[x]) * (4 if x in "yz" else 2)) for x in "abcyz")
    rows = [f'  {{"{n}@g0", cal__{safe(n)}, {{{b}}}, 1, 1, 0, 0, 0, 2, 2, {ROWS}, {MODE[n.split("_")[0]]}}},\n' for n in names]
    (cal / "list.txt").write_text("".join(f"{safe(n)}|tw_block_program|noqfp\n" for n in names))
    (cal / "cal_table.c").write_text('#include "cal_core.h"\n' + "".join(f"self_status cal__{safe(n)}({proto});\n" for n in names) + "const cal_entry cal_table[] = {\n" + "".join(rows) + "};\nconst unsigned cal_count = sizeof(cal_table) / sizeof(cal_table[0]);\n")
    return len(names)


if __name__ == "__main__" and sys.argv[1] == "gen":
    work = Path(sys.argv[2])
    blocks, names = json.loads(Path(sys.argv[3]).read_text()), sys.argv[4:]
    with ProcessPoolExecutor(int(__import__("os").environ.get("TW_JOBS", 24))) as ex:
        bad = [x for x in ex.map(one, [(n, str(work), blocks) for n in names]) if x[1]]
    for x in bad:
        print("FAILED", *x)
    if bad:
        sys.exit(1)
    (work / "names.json").write_text(json.dumps(names, indent=1) + "\n")
    print("programs:", table(work, names))


def reference(a, b, c, mode, chk=2):
    """float64 outputs of the checking run (chk repetitions: the last one reads slot (chk - 1) % 2): y[h, r, 0:128] = vp, y[h, r, 128:192] = a"""
    import numpy as np
    s = (chk - 1) % 2
    a, b, c = (x.astype(np.float64) for x in (a, b, c))
    vp = c[s][:, :, None] * (a[s, :, :, 128:] - a[s, :, :, :128])
    at = b[s, :, :, :64] * b[s, :, :, 64:]
    return vp if mode != -2 else None, at if mode != -1 else None


def stress_inputs(g):
    """derive3 stress kind (spirit of kda_inputs 'stress'): v shifted by +192 on 12.5 % of (head, channel); decay near 0 (2^-14 .. 2^-24, fp16
    subnormal range) on heads 0 1, near 1 (1 - k 2^-11) on heads 2 3; beta near 1 on heads 0..2 and 16 on head 3; qk x 8"""
    import numpy as np
    a = g.integers(-2048, 2048, SIZES["a"]) / 256
    sh = g.random((HEADS, 128)) < 0.125
    a[:, :, :, 128:] += 192 * sh[None, :, None, :]
    b = g.integers(-2048, 2048, SIZES["b"]) / 32
    d = np.exp2(-g.uniform(0, 8, SIZES["b"][:3] + (64,)))
    d[:, 0:2] = np.exp2(-g.uniform(14, 24, d[:, 0:2].shape))
    d[:, 2:4] = 1 - g.integers(0, 4, d[:, 2:4].shape) * 2.0 ** -11
    b[..., 64:] = d
    c = g.uniform(0, 1, SIZES["c"])
    c[:, 0:3] = g.uniform(0.95, 1.0, c[:, 0:3].shape)
    c[:, 3] = 16.0
    return {"a": a.astype(np.float16), "b": b.astype(np.float16), "c": c.astype(np.float16)}


def host(work, names, kind="normal"):
    """every program once on the host (gcc, plain C vectors): output vs float64, chk = 2 and 3; kind 'stress' = stress_inputs()"""
    import ctypes
    import numpy as np
    g, out = np.random.default_rng(5), {}
    for n in names:
        so = Path(work) / f"hextile/{n}/k.so"
        q = subprocess.run(["gcc", "-O1", "-w", "-shared", "-fPIC", "-DFIVE", f"-I{C.HERE}/host", f'-DGENERATED="{Path(work) / f"hextile/{n}/gen/generated.c"}"', "-o", so, C.HERE / "host/run.c", "-lm"], capture_output=True, text=True)
        if q.returncode:
            out[n] = ["gcc " + q.stderr[:300]]
            continue
        lib, bad = ctypes.CDLL(str(so)), []
        for chk in (2, 3):
            buf = {k: (g.integers(-2048, 2048, v) / 256).astype(np.float16) if k in "abc" else np.zeros(v, np.float32) for k, v in SIZES.items()}
            if kind == "stress":
                buf.update(stress_inputs(g))
            ptr = [x for k in "abcyz" for x in (buf[k].ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(buf[k].nbytes))]
            rc = lib.run5(*ptr, chk, ROWS, MODE[n.split("_")[0]])
            vp, at = reference(buf["a"], buf["b"], buf["c"], MODE[n.split("_")[0]], chk)
            y = buf["y"].astype(np.float64)
            for name, want, got in (("vp", vp, y[:, :, :128]), ("a", at, y[:, :, 128:])):
                if want is not None:
                    e = C.nmse(got, want)
                    if rc or not e <= C.LIMIT:
                        bad.append(f"chk {chk} {name} rc {rc} NMSE {e:.1e}")
        out[n] = bad
    return out


if __name__ == "__main__" and sys.argv[1] in ("host", "host-stress"):
    r = host(sys.argv[2], sys.argv[3:] or json.loads((Path(sys.argv[2]) / "names.json").read_text()), "stress" if sys.argv[1] == "host-stress" else "normal")
    print({n: b or "ok" for n, b in r.items()})
