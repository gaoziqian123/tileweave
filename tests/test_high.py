"""The blocks of tw_derive/nest.py and rowvec.py: every variant that is derived and rendered, for the blocks of the examples and for the made-up blocks of
general_blocks.py, compiled HexTile -> C -> gcc and compared with float64 references (tw_gen/check_high.py).  Needs TILELANG_ROOT and gcc.
usage: [TW_JOBS=8] python -B tests/test_high.py [block ..]          exit 0 when every variant passes"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / x) for x in ("tw_front", "tw_gen", "tw_derive")]
import check_high  # noqa: E402
import derive  # noqa: E402
import gen  # noqa: E402
import lang  # noqa: E402
import screen  # noqa: E402
from problems import P  # noqa: E402

JOBS = int(os.environ.get("TW_JOBS", 8))              # compile / run processes at a time
CASES = {"dsa_out": ["dsa_out:256", "dsa_out:96", "dsa_out:32"], "pack_q": [f"pack_q:{h}" for h in (32, 64, 96)], "dsa_w": [f"dsa_w:{h}" for h in (32, 64, 96)]}


def made_up():
    s = importlib.util.spec_from_file_location("general_blocks", ROOT / "tests/general_blocks.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return {k: lang.translate(v) for k, v in vars(m).items() if isinstance(v, lang.Block)}


def sources(p):
    e, out = gen.Eqs(p), {}
    for d in screen.dedup(p, [d for d in derive.derive_variants(p)[0] if d["fits"]]):
        if screen.stack(p, d) <= screen.D.STACK_EXPLICIT_MAX:
            try:
                v = gen.from_desc(d, p)
                t = gen.render(e, v)
                if 256 * t.count("H.local_vector_array(") <= screen.D.STACK_EXPLICIT_MAX:        # above it HexTile refuses the text (the estimate of screen.stack is too low for some)
                    out.setdefault(gen.name(v), t)
            except AssertionError as x:                                # a descriptor the generator has no form for
                if "not rendered" not in str(x):
                    raise
    return out


def premise_of(p): return json.dumps(dict(falling=p.get("falling", ()), order=p.get("order", ()), params={n: t.param for n, t in p["tensors"].items()}))


def one(job):
    k, v, c, f, premise = job
    q = subprocess.run([sys.executable, "-B", str(ROOT / "tw_gen/check_high.py"), c, str(f), premise], capture_output=True, text=True)
    try:
        return job, json.loads(q.stdout)
    except ValueError:
        return job, dict(ok=False, calls=0, nmse={}, bad=[q.stderr[-300:]])


def main():
    todo = {**{k: P[k] for k in P if k in check_high.ALL or k in CASES}, **made_up()}
    bad, jobs = [], []
    with tempfile.TemporaryDirectory() as t:
        for k, p in todo.items():
            if sys.argv[1:] and k not in sys.argv[1:]:
                continue
            for v, s in sources(p).items():
                f = Path(t) / f"{k}.{v}.py"
                f.write_text(s)
                jobs += [(k, v, c, f, premise_of(p)) for c in CASES.get(k, [k])]
        with ThreadPoolExecutor(JOBS) as ex:
            for (k, v, c, *_), r in ex.map(one, jobs):
                print(f"{c:14s} {v:24s} {'ok ' if r['ok'] else 'BAD'} {r['calls']:4d} calls, largest NMSE {max([0, *map(float, r['nmse'].values())]):.2g}", *r["bad"][:2], flush=True)
                bad += [] if r["ok"] else [f"{c}.{v}"]
    print(f"{len(jobs)} checks: " + ("PASS" if not bad else f"FAIL {bad}"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
