"""Checks of the frontend (run with python -B; works on a copy of tw_derive / tw_gen / tw_front / examples / tests / tw_kernel/steps in a temp dir).
  1. tw_gen/problems.P, built from the @block equations of examples/*.py, == the hand-written problem dicts of tests/golden/problems.json
     (deep equality; the equation text without a trailing newline), and for every problem whose equation text is not identical,
     derive_variants + render of both dicts are identical
  2. deliberately wrong blocks give a BlockError naming the file line
usage: python -B test_front.py <out dir>          writes summary.json"""
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent


def copy_tree():
    tmp = Path(tempfile.mkdtemp(prefix="tw_front_"))
    for d in ("tw_derive", "tw_gen", "tw_front", "examples", "tests", "tw_kernel/steps"):
        shutil.copytree(SRC / d, tmp / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return tmp


def sha(x): return hashlib.sha256(x.encode()).hexdigest()


def space_of(space, gen, derive, p):
    vs, _, _ = derive.derive_variants(p)
    out, refused = space.block_space(gen, p)
    srcs = {n: t for n, (d, v, t) in out.items()}
    return dict(derived=len(vs), rendered=len(srcs), descriptors_sha=sha(json.dumps(vs, default=str, sort_keys=True)),
                sources_sha=sha(json.dumps(srcs, sort_keys=True)), refused_sha=sha(json.dumps(refused, sort_keys=True))), srcs


WRONG = {
    "unknown_name": ("""
@block
def b(x: Tile[f16]):
    y = x + z >> Tile[f16]          # MARK
""", "unknown name `z`"),
    "state_not_reassigned": ("""
@block
def b(x: Tile[f16],
      m: State[Vec[f32]] = 0.):     # MARK
    y = x >> Tile[f16]
""", "state `m` is never reassigned"),
    "output_without_format": ("""
@block
def b(x: Tile[f16]):
    y = x * 2                       # MARK
""", "`y` is never used and has no output format"),
    "unsupported_operator": ("""
@block
def b(x: Tile[f16]):
    y = x ** 2 >> Tile[f16]         # MARK
""", "unsupported operator `x ** 2`"),
    "unsupported_function": ("""
@block
def b(x: Tile[f16]):
    y = abs(x) >> Tile[f16]         # MARK
""", "unsupported function `abs`"),
    "unknown_index_name": ("""
@block
def b(x: Row[f16, i // h]):         # MARK
    y = x >> Tile[f16]
""", "unknown name `h` in the index"),
    "assign_input": ("""
@block
def b(x: Tile[f16]):
    x = x * 2                       # MARK
""", "`x` is an input parameter"),
    "state_twice": ("""
@block
def b(x: Tile[f16], S: State[Vec[f32]] = 0.):
    S = S + sum_j(x)
    S = S * 2                       # MARK
""", "state `S` is reassigned twice"),
    "bad_pad": ("""
@block
def b(x: Tile[f16]):
    y = x >> Tile[f16].pad(cols="any")   # MARK
""", "pad(cols=...) must be one of"),
}


def wrong_blocks(tmp):
    sys.path.insert(0, str(tmp / "tw_front"))
    import importlib
    import lang
    res = {}
    for k, (body, want) in WRONG.items():
        text = "from __future__ import annotations\nfrom lang import *\ni = rows()\nj = cols(128)\n" + body
        f = tmp / f"wrong_{k}.py"
        f.write_text(text)
        importlib.invalidate_caches()
        line = next(n for n, l in enumerate(text.splitlines(), 1) if "# MARK" in l)
        sys.path.insert(0, str(tmp))
        try:
            m = importlib.import_module(f"wrong_{k}")
            lang.translate(m.b)
            res[k] = dict(ok=False, message="no error raised")
        except lang.BlockError as e:
            msg = str(e)
            res[k] = dict(ok=want in msg and f"{f}:{line}:" in msg, message=msg.replace(str(tmp), "<tmp>"), expected=want, line=line)
        finally:
            sys.path.remove(str(tmp))
    return res


def golden(tmp, T):
    """the hand-written problem dicts, decoded from tests/golden/problems.json"""
    sys.path.insert(0, str(tmp / "tests"))
    import canon

    def build(x):
        if isinstance(x, tuple) and len(x) == 2 and x[0] == "T" and isinstance(x[1], dict):
            return T(**{k: build(v) for k, v in x[1].items()})
        if isinstance(x, dict):
            return {k: build(v) for k, v in x.items()}
        if isinstance(x, tuple):
            return tuple(build(v) for v in x)
        if isinstance(x, list):
            return [build(v) for v in x]
        return x
    g = json.loads((tmp / "tests/golden/problems.json").read_text())
    return {k: {f: build(canon.decode(v)) for f, v in fields} for k, fields in g.items()}


def main(outd):
    outd = Path(outd)
    outd.mkdir(parents=True, exist_ok=True)
    tmp = copy_tree()
    for d in ("tw_derive", "tw_gen", "tw_front"):
        sys.path.insert(0, str(tmp / d))
    import derive
    import gen
    import space
    from problems import ORIGIN, P, T
    G = golden(tmp, T)
    eq, ok = {}, set(P) == set(G)
    for k, g in G.items():
        p = P[k]
        diff = sorted(f for f in set(p) | set(g) if p.get(f) != g.get(f))
        r = dict(example=ORIGIN[k], exact=not diff, differing_fields=diff, eqs_equal_after_strip=p["eqs"].rstrip("\n") == g["eqs"].rstrip("\n"),
                 tensor_order_same=list(p["tensors"]) == list(g["tensors"]))
        if diff:
            sp, srcp = space_of(space, gen, derive, p)
            sg, srcg = space_of(space, gen, derive, g)
            r.update(derive_render_identical=sp == sg and srcp == srcg, front=sp, golden=sg)
        ok &= (r["exact"] or (diff == ["eqs"] and r["eqs_equal_after_strip"] and r["derive_render_identical"])) and r["tensor_order_same"]
        eq[k] = r
        print(f"{k:15s} {ORIGIN[k]:24s} exact={r['exact']!s:5s} diff={diff}" + (f" render identical={r['derive_render_identical']}" if diff else ""))
    wr = wrong_blocks(tmp)
    for k, r in wr.items():
        print(f"error {k:24s} ok={r['ok']}  {r['message']}")
    ok &= all(r["ok"] for r in wr.values())
    summary = dict(pass_=bool(ok), problems=len(P), python=sys.version.split()[0], tmp_copy=str(tmp), equality=eq, errors=wr,
                   sources_tested_copy={n: sha((tmp / n).read_text()) for n in ("tw_front/lang.py", "tw_front/test_front.py", "tw_gen/problems.py",
                                                                    "tw_gen/gen.py", "tw_derive/derive.py", "tw_derive/graph.py", "tw_derive/space.py")})
    summary["pass"] = summary.pop("pass_")
    (outd / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    shutil.rmtree(tmp)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
