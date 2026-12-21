"""Phone block programs of the DERIVED space (2026-12-20 derive3); the program shells and tables are those of tw_gen bench.py (FA softmax) and bench_gdn.py
(GDN p3), only the block sources come from space.py's sources.json.
usage: <venv python> bench_derived.py fa  <work> <sources.json> <names file>      HexTile -> C per (variant, BC); cal/ table; sets.json
       <venv python> bench_derived.py gdn <work> <sources.json> <names file>      names: F_<fused name> (derived) | P3_existing"""
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

TW = Path(__file__).resolve().parents[1] / "tw_gen"
sys.path.insert(0, str(TW))
sys.dont_write_bytecode = True
import bench          # noqa: E402
import bench_gdn      # noqa: E402
import check_host as C  # noqa: E402


def gdn_one(job):
    n, text, work = job
    d = Path(work) / f"hextile/{n}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    if n == "P3_existing":
        src = bench_gdn.source(n)
    else:
        body = re.sub(r"@H\.worker\n.*?(?=\n\n|\Z)", "", text + "\n\n", flags=re.S)
        calls = "        gdn_p3_w1(0, 1, v[s, tid], ks[s, tid], beta[s, tid], vp[s, tid], 64, qk[s, tid], decay[s, tid], at[s, tid])"
        src = C.HEAD + body + bench_gdn.PROGRAM.replace("@CALLS@", calls)
    (d / "kernel.py").write_text(src)
    code = (f"import sys; sys.path[:0] = {[str(C.TL), f'{C.TL}/3rdparty/tvm/python']!r}; sys.path.insert(0, {str(d)!r}); import kernel as k\n"
            f"k.tw_block_program.compile(output_dir={str(d / 'gen')!r}, tensor_specs={ {k: dict(shape=list(v), dtype='float32' if k in 'yz' else 'float16') for k, v in bench_gdn.SIZES.items()}!r})")
    try:
        q = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, cwd=C.TL, timeout=int(os.environ.get("TW_TIMEOUT", 900)))
        return n, q.stderr[-400:] if q.returncode else None
    except subprocess.TimeoutExpired:
        return n, "timeout"


def main(kind, work, sources, names_file):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    S = json.loads(Path(sources).read_text())
    names = Path(names_file).read_text().split()
    jobs = int(os.environ.get("TW_JOBS", 32))
    if kind == "fa":
        src = S["softmax"]
        with ProcessPoolExecutor(jobs) as ex:
            bad = [x for x in ex.map(bench.one, [(n, BC, src[n], str(work)) for n in names for BC in bench.TOPS]) if x[2]]
        failed = sorted({x[0] for x in bad})
        ok = [n for n in names if n not in failed]
        (work / "sets.json").write_text(json.dumps(dict(names=ok, failed={x[0]: x[2] for x in bad}, fit=bench.FIT, eval=bench.EVAL), indent=1) + "\n")
        print("failed", failed, "programs, points:", bench.table(work, ok))
    else:
        src = S["gdn_p3_fused"]
        with ProcessPoolExecutor(jobs) as ex:
            bad = [x for x in ex.map(gdn_one, [(n, src.get(n[2:]), str(work)) for n in names]) if x[1]]
        failed = sorted(x[0] for x in bad)
        ok = [n for n in names if n not in failed]
        (work / "names.json").write_text(json.dumps(ok, indent=1) + "\n")
        (work / "failed.json").write_text(json.dumps(dict(bad), indent=1) + "\n")
        print("failed", len(failed), failed[:6], "programs:", bench_gdn.table(work, ok))


if __name__ == "__main__":
    main(*sys.argv[1:5])
