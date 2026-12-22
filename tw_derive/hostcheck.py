"""Host check of the derived space (tw_gen check_host: gcc, float64 reference, NMSE <= 5e-4, padding / finite rows, races, writes outside, inputs unchanged).
Fused GDN p3 programs: tw_gen bench_gdn host run (output vs float64, chk 2 and 3).  One subprocess per variant with a time limit (a variant whose HexTile ->
C or gcc does not finish in the limit is reported 'timeout' and is not legal).
usage: <venv python> hostcheck.py <tw_gen dir> <sources.json> <out json> [problems..]      (env TW_JOBS, TW_TIMEOUT seconds)
       <venv python> hostcheck.py --one <tw_gen dir> <problem> <source file> <work dir>"""
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def one_variant(tw, problem, src_file, work):
    sys.path.insert(0, tw)
    sys.dont_write_bytecode = True
    import check_host as CH
    text = Path(src_file).read_text()
    import check_ops as CO                                                # 2026-12-21: blocks of the other operators (operator input kinds, operator NMSE rule)
    if problem in CO.CASES:
        return CO.check(problem, text)
    if problem == "gdn_p3_fused":
        import re
        import bench_gdn as BG
        d = Path(work) / "hextile/F_x"
        d.mkdir(parents=True)
        body = re.sub(r"@H\.worker\n.*?(?=\n\n|\Z)", "", text + "\n\n", flags=re.S)
        calls = "        gdn_p3_w1(0, 1, v[s, tid], ks[s, tid], beta[s, tid], vp[s, tid], 64, qk[s, tid], decay[s, tid], at[s, tid])"
        (d / "kernel.py").write_text(CH.HEAD + body + BG.PROGRAM.replace("@CALLS@", calls))
        sys.path.insert(0, str(d))
        import kernel as k
        k.tw_block_program.compile(output_dir=str(d / "gen"), tensor_specs={kk: dict(shape=list(v), dtype="float32" if kk in "yz" else "float16") for kk, v in BG.SIZES.items()})
        bad = BG.host(work, ["F_x"])["F_x"]
        r = dict(ok=not bad, bad=bad[:3], nmse={}, calls=2)
        if os.environ.get("TW_STRESS"):                                  # derive3 criteria-v4: stress inputs, reported separately (not part of ok)
            sb = BG.host(work, ["F_x"], "stress")["F_x"]
            r["stress"] = dict(ok=not sb, bad=sb[:3])
        return r
    r = dict(ok=True, calls=0, nmse={}, bad=[])
    for k in range(len(CH.CASES[problem])):
        _, _, w, bad, calls = CH.one((problem, "x", text, k))
        r["calls"] += calls
        r["bad"] += [f"{CH.CASES[problem][k]}: {b}" for b in bad[:2]]
        r["ok"] &= not bad
        r["nmse"] = {x: max(w.get(x, 0), r["nmse"].get(x, 0)) for x in {*w, *r["nmse"]}}
    return r


def main(tw, sources, out, probs):
    S = json.loads(Path(sources).read_text())
    probs = probs or list(S)
    limit = int(os.environ.get("TW_TIMEOUT", 900))
    tmp = Path(tempfile.mkdtemp(prefix="twhost-", dir=os.environ.get("TW_TMP")))
    jobs = []
    for p in probs:
        for n, t in S[p].items():
            f = tmp / f"{p}.{n}.py".replace("+", "__")
            f.write_text(t)
            jobs.append((len(t), p, n, f))
    jobs.sort()
    res = json.loads(Path(out).read_text()) if Path(out).exists() else {}

    def run(job):
        _, p, n, f = job
        if n in res.get(p, {}):
            return p, n, res[p][n]
        w = tempfile.mkdtemp(prefix="w-", dir=tmp)
        t0 = time.time()
        try:
            q = subprocess.run([sys.executable, "-B", __file__, "--one", tw, p, str(f), w], capture_output=True, text=True, timeout=limit)
            r = json.loads(q.stdout.strip().splitlines()[-1]) if q.returncode == 0 else dict(ok=False, bad=["error: " + q.stderr[-300:]])
        except subprocess.TimeoutExpired:
            r = dict(ok=False, bad=[f"timeout {limit} s"], timeout=True)
        r["seconds"] = round(time.time() - t0, 1)
        subprocess.run(["rm", "-rf", w])
        return p, n, r
    done = 0
    with ThreadPoolExecutor(int(os.environ.get("TW_JOBS", 36))) as ex:
        for p, n, r in ex.map(run, jobs):
            res.setdefault(p, {})[n] = r
            done += 1
            if done % 100 == 0:
                Path(out).write_text(json.dumps(res) + "\n")
                print("done", done, "of", len(jobs), flush=True)
    Path(out).write_text(json.dumps(res, indent=0) + "\n")
    subprocess.run(["rm", "-rf", str(tmp)])
    for p in probs:
        d = res[p]
        print(p, "checked", len(d), "passed", sum(r["ok"] for r in d.values()), "timeout", sum(bool(r.get("timeout")) for r in d.values()),
              "failed", [n for n, r in d.items() if not r["ok"] and not r.get("timeout")][:8])


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        r = one_variant(*sys.argv[2:6])
        print(json.dumps(r, default=str))
    else:
        main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
