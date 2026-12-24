"""The block programs as packages for a phone, and their results.

    Kit(arch)                               SDK, NDK, library sources (environment, tw_pick/README.md)
    kit.object(key, C file, options, dir, limit)           hexagon-clang with the options of the whole-kernel packages  -> object file
    kit.package(points, calls, dir, jobs)   points: [(id, call id, object key, object)], calls: {call id: (buffers, loads)}  -> a directory with everything run.sh needs
    judge(result, limit, core)              one line of the runner, judged"""
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PER_LIB, TICKS = 200, 19.2                                                    # programs in one DSP library; ticks per us
CODE = {"float16": 0, "float32": 1, "int32": 2}
sha = lambda *x: hashlib.sha256("\0".join(map(str, x)).encode()).hexdigest()[:16]


def sh(cmd, log=None, **k):
    q = subprocess.run([str(x) for x in cmd], capture_output=True, text=True, **k)
    if log:
        with open(log, "a") as f:
            f.write(q.stdout + q.stderr)
    if q.returncode:
        raise RuntimeError(f"{' '.join(map(str, cmd))[:200]} ..: {(q.stderr or q.stdout)[-1500:]}")
    return q.stdout


class Kit:
    def __init__(s, arch):
        env = Path(os.environ.get("HEXAGON_ENV", Path.home() / "hexagon-env"))
        s.arch, s.env = arch, env
        s.sdk, s.ndk, s.cmake = env / "hexagon/6.7.0.0", env / "android/ndk/25.2.9519653", env / "android/cmake/4.1.2/bin"
        s.tools = s.sdk / "tools/HEXAGON_Tools/21.0.04"
        s.bin = s.tools / "Tools/bin"
        s.tree = Path(os.environ["HEXAGON_TREE"])
        s.rpcmem = Path(os.environ["RPCMEM_LIB"])
        s.htp = s.tree / "library/ggml/src/ggml-hexagon/htp"

    def flags(s, options=()):
        """the command of the whole-kernel packages (compiler_run: cmake toolchain file + generated_policy.cmake)"""
        a, q = s.arch, s.sdk / "rtos/qurt" / f"compute{s.arch}/include"
        inc = [q, q / "qurt", q / "posix", s.sdk / f"ipc/fastrpc/rtld/ship/toolv19_{a}", s.htp, s.tree / "library/ggml/include", s.tree / "library/self", s.tree / "library/self/include", HERE / "runner/dsp"]
        sys_inc = [s.sdk / "incs", s.sdk / "incs/stddef", s.sdk / "ipc/fastrpc/incs"]
        xqf = ["-mllvm", "-enable-xqf-gen=true"]
        return [f"-DSELF_HMX_SLOTS=32", "-DSELF_HVX_INLINE_PRIMITIVES", *(f"-I{x}" for x in inc), *(y for x in sys_inc for y in ("-isystem", str(x))), f"-mcpu={a}", f"-m{a}", f"-mhvx={a}", "-mhmx", "-fvectorize",
                "-Wall", "-Werror", "-fno-zero-initialized-in-bss", "-G0", "-fdata-sections", "-fpic", *xqf, "-O2", "-fPIC", "-mhvx-length=128B", "-O3", "-flto", "-fno-lto", "-fno-strict-aliasing", "-ffp-contract=off",
                "-Wno-unused-variable", "-Wno-unused-function", "-Wno-unused-but-set-variable", "-Wno-error=tautological-compare", *(y for o in options for y in ("-mllvm", o))]

    def object(s, key, c, options, out, limit=None):
        """limit: seconds after which the compiler is stopped (subprocess.TimeoutExpired)"""
        o = Path(out) / f"{key}.o"
        if not o.exists():
            w = o.with_suffix(".c")
            w.write_text(f'#include "self/runtime.h"\n#include "pick_core.h"\n#define self_buffer_alloc pick_alloc\n#define program pick_{key}\n#include "{Path(c).resolve()}"\n')
            sh([s.bin / "hexagon-clang", *s.flags(options), "-c", w, "-o", o.with_suffix(".tmp")], timeout=limit)
            o.with_suffix(".tmp").rename(o)
            w.unlink()
        return o

    def whole(s, key, c, options, out, limit=None):
        """a file that holds its own pick_<key> (final.py) -> object file"""
        o = Path(out) / f"{key}.o"
        if not o.exists():
            sh([s.bin / "hexagon-clang", *s.flags(options), "-c", c, "-o", o.with_suffix(".tmp")], timeout=limit)
            o.with_suffix(".tmp").rename(o)
        return o

    def _env(s, shim):
        shim.mkdir(parents=True, exist_ok=True)                               # the SDK's scripts call python3
        (shim / "python3").write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
        (shim / "python3").chmod(0o755)
        return dict(os.environ, PATH=f"{shim}:{s.cmake}:{os.environ['PATH']}", HEXAGON_SDK_ROOT=str(s.sdk), ANDROID_NDK_ROOT=str(s.ndk), PYTHONDONTWRITEBYTECODE="1")

    def host(s, out):
        """the program on the phone's CPU"""
        b = Path(out) / "b-host"
        if not (b / "pick_run").exists():
            e = s._env(Path(out) / "shim")
            sh(["cmake", "-B", b, "-S", HERE / "runner", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_TOOLCHAIN_FILE={s.ndk}/build/cmake/android.toolchain.cmake", "-DANDROID_ABI=arm64-v8a", "-DANDROID_PLATFORM=android-28",
                "-DANDROID_STL=c++_static", "-DPREBUILT_LIB_DIR=android_aarch64", f"-DHEXAGON_SDK_ROOT={s.sdk}", f"-DHEXAGON_TOOLS_ROOT={s.tools}", f"-DPICK_VENDOR_LIB={s.sdk}/ipc/fastrpc/remote/ship/android_aarch64/libcdsprpc.so",
                f"-DPICK_RPCMEM={s.rpcmem}"], b.with_suffix(".log"), env=e)
            sh(["cmake", "--build", b, "-j8"], b.with_suffix(".log"), env=e)
        return b / "pick_run"

    def library(s, name, table, out):
        """table: [(point id, object key, object)] -> lib<name>.so, its open symbols compared with those the phones are known to have"""
        d = Path(out) / f"b-{name}"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        objs = {k: o for _, k, o in table}
        (d / "list.txt").write_text("".join(f"{Path(o).resolve()}\n" for o in objs.values()))
        (d / "pick_table.c").write_text('#include "pick_core.h"\n' + "".join(f"self_status pick_{k}(self_buffer, int32_t, int32_t, self_runtime *, void *, size_t, void *, size_t);\n" for k in objs)
                                        + "const pick_entry pick_table[] = {\n" + "".join(f'    {{"{i}", pick_{k}}},\n' for i, k, _ in table) + f"}};\nconst unsigned pick_count = {len(table)};\n")
        e = s._env(Path(out) / "shim")
        sh(["cmake", "-B", d / "b", "-S", HERE / "runner/dsp", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_TOOLCHAIN_FILE={s.htp}/cmake-toolchain.cmake", f"-DDSP_VERSION={s.arch}", "-DPREBUILT_LIB_DIR=toolv19_" + s.arch,
            f"-DHEXAGON_SDK_ROOT={s.sdk}", f"-DHEXAGON_TOOLS_ROOT={s.tools}", f"-DHEXAGON_TREE={s.tree}", f"-DPICK_DIR={d}"], d / "log", env=e)
        sh(["cmake", "--build", d / "b", "-j4"], d / "log", env=e)
        so = Path(out) / f"lib{name}.so"
        shutil.copy(d / "b/libpick-skel.so", so)
        sh([s.bin / "hexagon-strip", "--strip-debug", so])
        known = set((HERE / "runner/known-symbols.txt").read_text().split())
        new = {x.split()[-1] for x in sh([s.bin / "hexagon-nm", "-D", so]).splitlines() if x.split()[-2:-1] == ["U"]} - known
        if new:
            raise RuntimeError(f"{so.name}: open symbols that no working package has: {sorted(new)}")
        shutil.rmtree(d / "b")
        return so

    def package(s, points, calls, out, jobs):
        out = Path(out)
        shutil.rmtree(out, ignore_errors=True)
        pkg = out / "pkg"
        pkg.mkdir(parents=True)
        points = sorted(points, key=lambda p: (p[1], p[0]))                    # the variants of one call in one library: compared inside one process
        libs, now = [], []
        for c in dict.fromkeys(p[1] for p in points):
            group = [p for p in points if p[1] == c]
            if now and len(now) + len(group) > PER_LIB:
                libs, now = libs + [now], []
            now = now + group
        libs += [now] if now else []
        host = s.host(out)
        with ThreadPoolExecutor(max(1, jobs // 4)) as x:
            made = list(x.map(lambda k: s.library(f"pick{k}", [(i, key, o) for i, _, key, o in libs[k]], out / "build"), range(len(libs))))
        lines = []
        for c, (bufs, loads) in calls.items():
            lines.append(f"call {c} {len(bufs)} {len(loads)} {c}.bin")
            given, asked = set().union(*(set(i) for _, i, _ in loads)), set().union(*(set(w) for _, _, w in loads))
            for n, elements, dt in bufs:
                lines.append(f"buf {elements * (2 if dt == 'float16' else 4)} {CODE[dt]} {int(n in given)} {int(n in asked)}")
            with open(pkg / f"{c}.bin", "wb") as f:
                for pick, fill in ((1, 0), (2, np.nan)):
                    for x in loads:
                        for n, elements, dt in bufs:
                            if n in (given if pick == 1 else asked):
                                v = x[pick].get(n)
                                f.write(raw(np.full(elements, fill) if v is None else v.reshape(-1), dt))
        for k, l in enumerate(libs):
            lines += [f"point {i} {c} pick{k}" for i, c, *_ in l]
        (pkg / "manifest.txt").write_text("\n".join(lines) + "\n")
        shutil.copy(host, pkg / "pick_run")
        for so in made:
            shutil.copy(so, pkg / so.name)
        (pkg / "libs.txt").write_text("".join(f"pick{k}\n" for k in range(len(libs))))
        shutil.copy(HERE / "runner/run.sh", out / "run.sh")
        (out / "pkg.sha256").write_text(sh(["sha256sum", *sorted(x.name for x in pkg.iterdir())], cwd=pkg))
        return out


def raw(v, dt):
    if dt == "int32":
        return np.where(np.isnan(v.astype(np.float64)), -2 ** 31, v).astype(np.int32).tobytes()
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return v.astype(np.float16 if dt == "float16" else np.float32).tobytes()


def judge(p, limits, core):
    """one line of pick_run -> dict(us per call or None, problems)"""
    bad = []
    if p["rc"] or p["status"]:
        return dict(us=None, wrong=[f"rc {p['rc']} status {p['status']} buffers {p['buffers']}"], noisy=[])
    e = max([x for l in p["nmse"] for x in l], default=math.inf)
    if not e <= limits:
        bad.append(f"NMSE {e:.2e} > {limits:g}")
    c, r, noisy = p["clock"], np.array(p["runs"], float), []
    if c[0] or c[4] or [c[1], c[5]] != [core] * 2 or c[3] != c[7]:              # the clock of HMX: the same before and after; times at different clocks are never compared
        noisy.append(f"clocks {c[1]} {c[5]} HMX {c[3]} {c[7]}")
    f, m = r[r[:, 0] == p["few"]], r[r[:, 0] == p["many"]]
    us = float(np.median((m[:, 1] - f[:, 1]) / (p["many"] - p["few"]) / TICKS))
    return dict(us=us, wrong=bad, noisy=noisy if us > 0 else noisy + ["no time"], nmse=e, hmx=c[3])
