"""Small shapes: generate, compile, run on the simulator, compare with FP64.  No phone.
usage: <python with TileLang> -B test_small.py <new output dir> [case ...]
Every case runs at three timings: DMA and matrix jobs as late as the waits allow, at submission, and at random moments with NaN in the fresh on-chip
memory.  A fourth run is a control: in a copy of the generated C the waits that the compiler adds by itself before a worker touches a matrix
operand are switched off, so only the waits of generate.py are left.  All outputs must be the same bits."""
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
W, P = HERE.parent, HERE.parents[2]
sys.path[:0] = [str(HERE), str(W), str(W / "codegen")]
import case as FA
import gemm_case as GEMM
from generate import generate

# outside this repository (simulator runs only): TileLang with the Hexagon extension, the Hexagon tree (library/self), the measurement kits, the SDK tools
TL = Path(os.environ.get("TILELANG_ROOT", P / "tilelang"))
L = Path(os.environ.get("HEXAGON_TREE", P / "hexagon")) / "library/self"
RESULTS = Path(os.environ.get("TW_RESULTS", P / "hexagon-build/results"))
S = RESULTS / "dev-hw-calib-20261215/h3-measure/scripts"
T = Path(os.environ.get("HEXAGON_TOOLS_BIN") or f"{os.environ.get('HEXAGON_ENV', str(Path.home() / 'hexagon-env'))}/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/bin")
CPU = "-mcpu=v81 -mv81 -mhvx=v81 -mhvx-length=128B"
FLAGS = (f"{CPU} -mhmx -fvectorize -G0 -fdata-sections -ffunction-sections -mllvm -enable-xqf-gen=true -O3 -fno-lto -fno-strict-aliasing "
         f"-ffp-contract=off -DSELF_HMX_SLOTS=32 -I{L} -I{L}/include -w").split()
ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": f"{TL}:{TL}/3rdparty/tvm/python", "TVM_LIBRARY_PATH": f"{TL}/build/lib"}
# inputs and verdict of codegen/case.py and gemm_case.py; C flags of the phone packages of the two kernels
OPS = {"fa": dict(skeleton="../examples/fa_prefill.py", blocks="fa_prefill.json", code="runs/fill-1/round1", names=("S", "H", "KVH"), mod=FA, flags=["-mllvm", "-disable-handle-qfp", "-include", str(S / "sw_scatter.h")]),
       "fa_nomask": dict(skeleton="../examples/fa_prefill_nomask.py", names=("S", "H", "KVH"), mod=FA, flags=["-mllvm", "-disable-handle-qfp", "-include", str(S / "sw_scatter.h"), "-DNT=4",      # no cases here, see pipeline.py
                         "-DCALL=fa_nomask_prefill(B(0, SELF_F16), B(1, SELF_F16), B(2, SELF_F16), B(3, SELF_F32), &rt, X, db, vtcm, vb)"]),
       "fa_range": dict(skeleton="../examples/fa_prefill_range.py", names=("S", "H", "KVH"), mod=FA, flags=["-mllvm", "-disable-handle-qfp", "-include", str(S / "sw_scatter.h")]),      # no cases here either
       "gemm": dict(skeleton="../examples/gemm_prefill_packed.py", blocks="gemm_prefill.json", code="runs/gemm-fill-1/round2", names=("M", "N", "K"), mod=GEMM, flags=["-Dgemm_prefill_packed=gemm_prefill"])}
F, L_, M, V, X, O, C = ("fetch_k+fetch_v+fetch_mask", "layout_q+fetch_q+layout_k", "multiply_qk", "layout_v", "softmax", "multiply_pv+invert_sums+normalize", "convert_out+write_out")
RINGS = ["k_raw", "v_raw", "k_tiles", "scores", "v_tiles", "probs+rescale"]
W_, A, B, Y = "fetch_w", "layout_x", "multiply", "store_y"
# (operator, shape, block sizes, steps with delays, slots of the rings)
CASES = {
    "fa-serial": ("fa", (200, 4, 2), (96, 128), [(F, 0), (L_, 0), (M, 0), (V, 0), (X, 0), (O, 0), (C, 0)], [1] * 6),             # no overlap between units; both last blocks short
    "fa-shift": ("fa", (200, 4, 2), (96, 128), [(F, 0), (L_, 1), (X, 2), (M, 1), (O, 2), (V, 1), (C, 3)], [2, 2, 2, 1, 2, 2]),    # the plan of codegen/case.py
    "fa-s1024": ("fa", (128, 8, 2), (96, 128), [(F, 0), (O, 2), (L_, 0), (X, 1), (M, 0), (C, 2), (V, 0)], [1, 1, 1, 1, 2, 1]),    # order of the S=1024 plan, one K/V block per head
    "fa-s256": ("fa", (192, 4, 2), (64, 64), [(F, 0), (X, 2), (O, 2), (L_, 1), (M, 1), (V, 1), (C, 2)], [2, 2, 1, 1, 1, 1]),      # order of the S=256 plan, everything full
    "fa-mask5": ("fa", (290, 2, 1), (160, 64), [(F, 0), (V, 1), (L_, 0), (X, 1), (M, 0), (C, 2), (O, 1)], [3, 2, 1, 1, 2, 1]),    # five K/V blocks: more than mask slots; three slots; one head
    "gemm-a": ("gemm", (77, 224, 128), (64, 96), [(W_, 0), (A, 0), (Y, 2), (B, 0)], [2, 2]),
    "gemm-b": ("gemm", (128, 512, 256), (64, 128), [(W_, 0), (A, 0), (B, 0), (Y, 1)], [2, 2]),
    "gemm-c": ("gemm", (33, 96, 96), (64, 128), [(W_, 0), (A, 0), (B, 1), (Y, 2)], [2, 2])}


def plan(name):
    op, shape, (br, bc), steps, slots = CASES[name]
    rings = RINGS if op == "fa" else ["w_tiles", "acc"]
    return dict(shape=dict(zip(OPS[op]["names"], shape)), tiles=dict(BR=br, BC=bc), steps=[dict(blocks=s.split("+"), delay=d) for s, d in steps], ring_slots=dict(zip(rings, slots)))


def sh(cmd, log, **k):
    with open(log, "w") as f:
        if subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, **k).returncode:
            raise RuntimeError(f"{log}:\n" + "\n".join(Path(log).read_text().splitlines()[-12:]))


def replay(op):
    """The stubs of the FA replay (real products), one main() per operator; fill 99 = NaN in all of the on-chip memory."""
    c = (S / "replay_num.c").read_text()
    if op not in ("fa", "fa_range"):                           # same arguments: the main() of the FA replay
        c = c[:c.index("int main(")] + (W / "codegen/gemm_replay_main.c").read_text()
    new, n = re.subn(r"fillr\(vtcm, vb, fill \+ 7, 1\);", "if (fill == 99) memset(vtcm, 0x7F, vb); else fillr(vtcm, vb, fill + 7, 1);", c)
    assert n == 1, "the replay changed"
    return new


def link(op, shape, c_file, d, elf="sim.elf"):
    """generated C -> simulator program"""
    (d / "replay.c").write_text(replay(op))
    size = [f"-D{a}={x}" for a, x in zip(("SS", "HH", "KH"), shape)]
    sh([T / "hexagon-clang", *FLAGS, *OPS[op]["flags"], "-DSELF_HVX_INLINE_PRIMITIVES", f'-DGEN_C="{c_file}"', *size, "-c", d / "replay.c", "-o", d / "k.o"], d / "cc.log")
    sh([T / "hexagon-clang", *FLAGS, *OPS[op]["flags"], "-c", L / "hvx/reorder/f16.c", "-o", d / "f.o"], d / "cc2.log")
    sh([T / "hexagon-clang", *CPU.split(), "-mhvx-ieee-fp", "-O3", f"-I{L}/include", "-c", S / "replay_mma.c", "-o", d / "m.o"], d / "cc3.log")
    sh([T / "hexagon-clang", "-mv81", d / "k.o", d / "f.o", d / "m.o", "-o", d / elf, "-Wl,--gc-sections", "-lm", "-lhexagon"], d / "ld.log")


def one(name, out, op=None, p=None, blocks=None, code=None):
    """A case of the table, or any plan p of operator op with its block records and code."""
    op, p = op or CASES[name][0], p or plan(name)
    o, d = OPS[op], out / name
    shape = tuple(p["shape"][n] for n in o["names"])
    d.mkdir()
    generate(W / o["skeleton"], blocks or W / "reference/outer" / o["blocks"], p, code or W / o["code"], d / "kernel.py")
    sh([sys.executable, "-B", HERE / "build.py", d / "kernel.py", d / "gen"], d / "gen.log", env=ENV, cwd=TL)
    link(op, shape, d / "gen/generated.c", d)
    text, n = re.subn(r"hx_hmx_hazard_wait\(&hx_hmx_scope", "hx_skip(&hx_hmx_scope", (d / "gen/generated.c").read_text())
    (d / "control.c").write_text(text)
    link(op, shape, d / "control.c", d, "control.elf")
    o["mod"].CASES[name] = (shape, p) if op == "gemm" else dict(zip(o["names"], shape), par=p["tiles"], nomask=op == "fa_nomask")
    head, data = o["mod"].make(name)[-2:]
    (d / "in.request").write_bytes(head + data)
    got = []
    for elf, mode, fill in (("sim", 1, 18), ("sim", 0, 18), ("sim", 7, 99), ("control", 1, 18)):
        tag = f"{elf}-{mode}-{fill}"
        f = d / f"out-{tag}"
        sh([T / "hexagon-sim", "--mv81", "--quiet", d / f"{elf}.elf", "--", mode, fill, 0, d / "in.request", f], d / f"{tag}.log", timeout=1500)
        log = (d / f"{tag}.log").read_text()
        if "status 0 " not in log:
            return f"运行出错：{log[-300:]}"
        got.append(f.read_bytes())
    r = o["mod"].judge(name, d / "in.request", d / "out-sim-1-18")
    return r + (f"，三种执行时机和去掉编译器 {n} 处自动等待的对照，输出逐位相同" if len(set(got)) == 1 else "，但几次输出不同：" + str([x == got[0] for x in got]))


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True)

    def safe(n):
        try:
            return one(n, out)
        except (RuntimeError, SystemExit, subprocess.TimeoutExpired) as e:
            return f"失败 {e}"
    names = sys.argv[2:] or list(CASES)
    with ThreadPoolExecutor(4) as ex:
        res = dict(zip(names, ex.map(safe, names)))
    print("\n".join(f"{n}: {r}" for n, r in res.items()))
    (out / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    sys.exit(not all(r.startswith("OK") and r.endswith("相同") for r in res.values()))
