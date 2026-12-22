"""Phone package for the price of single blocks: several implementations, a few sizes each.   usage: see pack.sh
Result: <out>/{points.json, golden.json, plan.txt, pkg/, pkg.sha256, tool/, gen/, summary.json}; then session/run.sh <out> go <session>, price.py <out> <session>...
Runner, measuring protocol, build and evidence hashes are those of dev-hw-calib-20261215 (read only, used in place)."""
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import os

from check import CALIB, ENV, FLAGS, HERE, HX, L, NOQFP, P, RESULTS, SCATTER, T, TIME, check, generate, source, up

THREADS, MIB = 6, 1 << 20
HEXENV = Path(os.environ.get("HEXAGON_ENV", str(Path.home() / "hexagon-env")))
SDK, NDK = HEXENV / "hexagon/6.7.0.0", HEXENV / "android/ndk/25.2.9519653"
SOLVER = RESULTS / "dev-solver-calib-20261215"
# programs of the calibration that keep the matrix engine busy during the clock check; they are measured as well and show whether the phone is as fast as it was then
GATE = ["hs_24x30d1", "ha_24x16p1d1", "sm_192x640g4", "p_v1n1d12h6"]
PROCESSES, PAIRS = 4, 8
cd = lambda a, b: -(-a // b)
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()


def softmax_point(rows, BC, role):
    top, n = up(rows, 32), cd(cd(rows, 64), THREADS)
    return dict(tag=f"{rows}x{BC}", role=role, params=dict(rows=rows, BC=BC), chk=2, walk=4, x=dict(group=n, cell=n * cd(BC, 64)), minus=None,
                shapes=dict(a=(top, BC), b=(8, 8), c=(8, 8), y=(top, BC), z=(top // 32, 32, 32)))


def norm_point(rows, cols, role):
    """a repetition writes the next part of 16 MiB, then 19 us of other work; the program with nothing but that work is taken off"""
    top, passes, n = up(rows, 32), 16 * MIB // (rows * cols * 4) // 4 * 4, 2 * cd(cd(rows, 2), THREADS)
    return dict(tag=f"{rows}x{cols}", role=role, params=dict(rows=rows, cols=cols, passes=passes), chk=8, walk=passes, x=dict(row=n, kib=n * max(cols * 4, 512) / 1024, cols=cols), minus="none",
                shapes=dict(a=(top, cols), b=(8, 8), c=(8, 8), y=(rows * passes, cols), z=(8, 8)))


def range_point(rows, S, role, first=0, last=0):
    """Nothing open: every column is looked at, which is the amount in the block records.  Points with an open part are only shown, the work then depends on how the block is written."""
    return dict(tag=f"{rows}x{S}" + (f"o{first}_{last}" if last else ""), role=role, params=dict(rows=rows, S=S, first=first, last=last), chk=2, walk=2, x=dict(scan=rows * cd(S, 64)), minus=None,
                shapes=dict(a=(8, 8), b=(8, 8), c=(8, 8), y=(8, 32), z=(8, 32)))


# x: work of the busiest thread in one run of the block.  held: never in the fit
POINTS = {"find_range": [range_point(*p) for p in ((128, 1024, "fit"), (192, 1024, "fit"), (192, 4096, "fit"), (512, 512, "fit"), (192, 2048, "held"), (352, 1024, "held"),
                                                   (192, 4096, "shown", 0, 4096), (192, 4096, "shown", 0, 2048), (192, 1024, "shown", 0, 512))],
          "softmax_nomask": [softmax_point(*p) for p in ((384, 64, "fit"), (384, 512, "fit"), (768, 256, "fit"), (768, 640, "fit"), (384, 256, "held"), (1152, 320, "held"))],
          "norm_out": [norm_point(*p) for p in ((288, 128, "fit"), (768, 128, "fit"), (288, 256, "fit"), (576, 256, "fit"), (576, 128, "held"), (480, 256, "held"), (480, 192, "held"))]
          + [dict(tag="none", role="base", params=dict(rows=192, cols=128, run=0), chk=8, walk=4, x={}, minus=None, shapes=dict(a=(192, 128), b=(8, 8), c=(8, 8), y=(8, 32), z=(8, 8)))]}


def specs(shapes):
    return {k: dict(shape=list(v), dtype="float32" if k == "y" else "float16") for k, v in shapes.items()}


def sh(cmd, log, **k):
    with open(log, "w") as f:
        if subprocess.run(["nice", *map(str, cmd)], stdout=f, stderr=subprocess.STDOUT, **k).returncode:
            raise SystemExit(f"{log}:\n" + "\n".join(Path(log).read_text().splitlines()[-15:]))


def bytes_of(q):
    return [math.prod(q["shapes"][k]) * (4 if k == "y" else 2) for k in "abcyz"]


def table(pts, out):
    """work/cal: sources and point table in the form that the runner builds from"""
    cal = out / "cal"
    (cal / "src").mkdir(parents=True)
    name = "self_buffer, self_buffer, self_buffer, self_buffer, self_buffer, int32_t, self_runtime *, void *, size_t, void *, size_t"
    for q in pts:
        shutil.copyfile(q["c_file"], cal / f"src/{q['id']}.c")
    (cal / "list.txt").write_text("".join(f"{q['id']}|{q['entry']}|{'noqfp' if q['noqfp'] else '-'}\n" for q in pts))
    (cal / "cal_table.c").write_text('#include "cal_core.h"\n' + "".join(f"self_status cal__{q['id']}({name});\n" for q in pts) + "const cal_entry cal_table[] = {\n" + "".join(
        f'  {{"{q["id"]}", cal__{q["id"]}, {{{", ".join(map(str, bytes_of(q)))}}}, {q["kind"][0]}, {q["kind"][1]}, 0, {q["shapes"]["b"][0]}, {q["shapes"]["b"][1]}, {q["chk"]}, {q["walk"]}}},\n' for q in pts)
        + "};\nconst unsigned cal_count = sizeof(cal_table) / sizeof(cal_table[0]);\n")
    return cal


def simulate(pts, cal, d):
    """result hashes of the checking runs, from the same generated C on the simulator"""
    d.mkdir()
    cc = [T / "hexagon-clang", *FLAGS, f"-I{CALIB}/runner/dsp", *SCATTER]
    jobs = [[*cc, *(NOQFP if q["noqfp"] else []), "-DSELF_HVX_INLINE_PRIMITIVES", f"-D{q['entry']}=cal__{q['id']}", "-c", cal / f"src/{q['id']}.c", "-o", d / f"{q['id']}.o"] for q in pts]
    jobs += [[*cc, "-c", f, "-o", d / f"zz_{f.stem}.o"] for f in (cal / "cal_table.c", CALIB / "runner/sim/main.c", *(L / x for x in ("hvx/reorder/f16.c", "hvx/reorder/diagonal_f16.c", "hvx/reorder/transpose_words.c", "buffer/buffer.c")))]
    with ThreadPoolExecutor(24) as ex:
        list(ex.map(lambda j: sh(j, Path(j[-1]).with_suffix(".log")), jobs))
    sh([T / "hexagon-clang", "-mv81", *(j[-1] for j in jobs), "-o", d / "sim.elf", "-Wl,--gc-sections", "-lm", "-lhexagon"], d / "ld.log")

    def one(i):
        f = d / f"run-{pts[i]['id']}.log"
        sh([T / "hexagon-sim", "--mv81", "--quiet", d / "sim.elf", "--", i, 0], f, timeout=290)
        m = re.search(r"^SIM (\w+) status (-?\d+) reps \d+ guard (\d+) y (\w+) z (\w+) nonfinite (\d+) nonzero (\d+)", f.read_text(), re.M)
        assert m and m[1] == pts[i]["id"] and m[2] == m[3] == m[6] == "0" and (int(m[7]) > 0 or pts[i]["role"] == "base"), f.read_text()[-300:]
        return dict(y=m[4], z=m[5], source="sim")
    own = [i for i, q in enumerate(pts) if q["role"] != "gate"]
    with ThreadPoolExecutor(24) as ex:
        return dict(zip((pts[i]["id"] for i in own), ex.map(one, own)))


def build(cal, out, pkg):
    """as dev-hw-calib-20261215/scripts/build-local.sh"""
    b, tools = out / "build", SDK / "tools/HEXAGON_Tools/21.0.04"
    shim = out / "pyshim"
    shim.mkdir()
    (shim / "python3").write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
    (shim / "python3").chmod(0o755)
    env = {**ENV, "PATH": f"{shim}:{HEXENV}/android/cmake/4.1.2/bin:{ENV['PATH']}", "HEXAGON_SDK_ROOT": str(SDK), "ANDROID_NDK_ROOT": str(NDK)}
    sh(["cmake", "-B", b, "-S", CALIB / "runner", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_TOOLCHAIN_FILE={NDK}/build/cmake/android.toolchain.cmake", "-DANDROID_ABI=arm64-v8a", "-DANDROID_PLATFORM=android-28",
        "-DANDROID_STL=c++_static", "-DPREBUILT_LIB_DIR=android_aarch64", f"-DHEXAGON_SDK_ROOT={SDK}", f"-DHEXAGON_TOOLS_ROOT={tools}", "-DHANDOFF_ARCH=v81", f"-DHANDOFF_VENDOR_LIB={SDK}/ipc/fastrpc/remote/ship/android_aarch64/libcdsprpc.so",
        f"-DHANDOFF_RPCMEM={next((SOLVER / 'work/tool').glob('rpcmem-*.a'))}", f"-DHEXAGON_TREE={HX}", f"-DCAL_DIR={cal}"], out / "configure.log", env=env)
    sh(["cmake", "--build", b, "-j32"], out / "build.log", env=env)
    pkg.mkdir()
    shutil.copy(b / "cal_run", pkg)
    shutil.copy(b / "cal-dsp-prefix/src/cal-dsp-build/libcal-skel.so", pkg)
    sh([T / "hexagon-strip", "--strip-debug", pkg / "libcal-skel.so"], out / "strip.log")
    # every symbol the library leaves open must also be open in a library that has run on the phone: the one of the calibration, or ggml
    opened = lambda f: {x.split()[-1] for x in subprocess.run([T / "hexagon-nm", "-D", "--undefined-only", f], capture_output=True, text=True, check=True).stdout.splitlines()}
    ran = [CALIB / "work/pkg/libcal-skel.so", *(RESULTS / "dev-ggml-latest-baseline-20261210/packages").glob("pkg-*/libggml-htp-v81.so")]
    new = opened(pkg / "libcal-skel.so") - set().union(*map(opened, ran))
    assert not new, f"unknown open symbols {new}"
    shutil.rmtree(b)


def estimate(pts):
    """seconds under the lock.  From sessions h1 to h5 of the calibration: clock check 9 to 10 s, start and end 8 s, a process 1.5 s + 16 ms per point + its runs (program h3)"""
    us = {"find_range": lambda q: .2 + .004 * q["x"]["scan"], "norm_out": lambda q: 19.3 + q["x"].get("row", 0) * .13, "softmax_nomask": lambda q: .3 + 1.2 * q["x"]["group"] + .9 * q["x"]["cell"]}
    one = 1.5
    for q in pts:
        many = 0 if q["role"] == "gate" else max(4 * q["walk"] * us[q["block"]](q) * 1e-6, 4e-4, 4 * 1.5e-4)
        one += .016 + 2 * 4e-9 * sum(bytes_of(q)) + many * (1.25 * PAIRS + PAIRS // 4 * .5 + 2) + PAIRS * 2.25 * 1.5e-4
    return dict(one_process_s=round(one, 1), session_s=round(2 * 10 + 8 + PROCESSES * (one + .5)))


def main(out, groups):
    t0 = time.time()
    out.mkdir(parents=True)
    work = out / "work"
    work.mkdir()
    log = {}
    with ThreadPoolExecutor(4) as ex:                                                  # nothing unchecked goes to the phone
        res = dict(zip(groups, ex.map(lambda g: check(groups[g][1], groups[g][0], work / f"check-{g}"), groups)))
    for g, (ok, lines) in res.items():
        log[g] = dict(block=groups[g][0], folder=str(groups[g][1]), code_sha256=sha(groups[g][1] / f"{groups[g][0]}.py") if ok else None, check=lines)
        if not ok:
            raise SystemExit(f"实现 {g} 没有通过单块检查：\n" + "\n".join(lines))
    print(f"{len(groups)} implementations passed check.sh, {time.time() - t0:.0f} s")
    old, gold = {q["id"]: q for q in json.loads((CALIB / "model/points.json").read_text())["points"]}, json.loads((CALIB / "model/golden.json").read_text())
    known = json.loads((CALIB / "model/calib-H.json.report.json").read_text())["points"]
    pts = [dict(id=f"{g}_{p['tag']}", impl=g, block=b, entry="program", noqfp=True, kind=[1, 1], group="block", **{**p, "minus": p["minus"] and f"{g}_{p['minus']}"}) for g, (b, _) in groups.items() for p in POINTS[b]]
    for g, (b, d) in groups.items():
        assert not source(b, d, TIME[b], work / f"{g}.py")

    def gen(q):
        e = generate(work / f"{q['impl']}.py", specs(q["shapes"]), q["params"], work / f"gen-{q['id']}")
        if e:
            raise SystemExit(f"{q['id']}: {e}")
        q["c_file"] = str(work / f"gen-{q['id']}/generated.c")
        m = json.loads((work / f"gen-{q['id']}/lowering-manifest.json").read_text())
        q["vtcm"] = m["workspace"]["program"]["conservative_workspace_bytes"]["vtcm"]
        assert q["vtcm"] <= 8 * MIB and bytes_of(q)[3] <= 32 * MIB and m["runtime_symbols"] == [dict(name="reps", dtype="int32")], q["id"]
    with ThreadPoolExecutor(24) as ex:
        list(ex.map(gen, pts))
    for i in GATE:
        q = old[i]
        pts.append(dict(id=i, role="gate", entry=q["entry"], noqfp=q["src"] == "cal_fa", kind=q["kind"], shapes=q["shapes"], chk=q["chk"], walk=q["walk"], group=q["group"], minus=None, x={}, known_us=known[i]["us"], c_file=str(CALIB / f"gen/{i}/generated.c")))
        assert sha(pts[-1]["c_file"]) == q["build"]["generated_c_sha256"]
    print(f"{len(pts)} programs generated, {time.time() - t0:.0f} s")
    cal = table(pts, work)
    golden = simulate(pts, cal, work / "sim")
    golden.update({i: gold[i] for i in GATE})
    print(f"result hashes from the simulator, {time.time() - t0:.0f} s")
    build(cal, work, out / "pkg")
    shutil.copytree(work / "cal", out / "gen")
    (out / "pkg.sha256").write_text("".join(f"{sha(f)}  {f.name}\n" for f in sorted((out / "pkg").iterdir())))
    shutil.copytree(CALIB / "tool/pkg-cp", out / "tool/pkg-cp")
    shutil.copy(CALIB / "tool/pkg-cp.sha256", out / "tool")
    shutil.copytree(HERE / "session/remote", out / "tool/remote")
    (out / "tool/gate.txt").write_text(",".join(GATE) + "\n")
    for q in pts:
        q["c_sha256"] = sha(q.pop("c_file"))
    (out / "points.json").write_text(json.dumps(pts, indent=1) + "\n")
    (out / "golden.json").write_text(json.dumps(golden, indent=1) + "\n")
    (out / "plan.txt").write_text("gate g-start\n" + "".join(f"cal s{i} {PAIRS} {20 + i}\n" for i in range(1, PROCESSES + 1)) + "gate g-end\n")
    e = estimate(pts)
    assert e["session_s"] < 240, f"session too long {e}"
    s = dict(status="DEVELOPMENT RESULT, NOT AUDITED", phone="${DEVICE_SERIAL}", implementations=log, points=len(pts), processes=PROCESSES, pairs=PAIRS, estimate=e, pack_seconds=round(time.time() - t0),
             package_sha256={l.split()[1]: l.split()[0] for l in (out / "pkg.sha256").read_text().splitlines()})
    shutil.rmtree(work / "sim")
    (out / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: s[k] for k in ("points", "estimate", "pack_seconds", "package_sha256")}))


if __name__ == "__main__":
    groups = {}
    for a in sys.argv[2:]:
        m = re.fullmatch(r"([A-Za-z]\w{0,15})=(\w+):(.+)", a)
        if not m or m[2] not in TIME or m[1] in groups:
            sys.exit(f"bad argument {a}; usage: pack.sh <new out dir> <name>=<block>:<dir with block.py> ...   blocks: {list(TIME)}")
        groups[m[1]] = (m[2], Path(m[3]).resolve())
    if not groups or Path(sys.argv[1]).exists():
        sys.exit("usage: pack.sh <new out dir> <name>=<block>:<dir with block.py> ...")
    main(Path(sys.argv[1]).resolve(), groups)
