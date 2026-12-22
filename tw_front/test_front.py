"""Checks of the frontend (run with python -B; works on a copy of tw_derive / tw_gen / tw_front in a temp dir).
  1. translate(blocks.X) == problems.P[X] for every problem that blocks.py writes in the frontend style (deep equality; differences listed), and derive_variants + render of both dicts are identical
  2. deliberately wrong blocks give a BlockError naming the file line
  3. line counts of blocks.py and of the same entries in problems.py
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
    for d in ("tw_derive", "tw_gen", "tw_front"):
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


def line_counts(tmp):
    code = lambda ls: [l for l in ls if l.strip() and not l.strip().startswith("#")]
    b = (tmp / "tw_front" / "blocks.py").read_text().splitlines()
    p = (tmp / "tw_gen" / "problems.py").read_text().splitlines()
    start = next(n for n, l in enumerate(p) if l.startswith("LOG2E"))         # after the docstring and T: LOG2E, ONLINE, online(), P
    bdoc = next(n for n, l in enumerate(b) if l.startswith("from __future__"))
    pe, be = p[start:], b[bdoc:]
    return dict(blocks_py_total=len(b), blocks_py_code=len(code(be)), blocks_py_chars=sum(len(l) for l in code(be)),
                problems_py_entries_code=len(code(pe)), problems_py_entries_chars=sum(len(l) for l in code(pe)),
                note="code = non-blank, non-comment lines; problems.py counted from LOG2E (the 8 entries with their helpers ONLINE / online()), blocks.py from its imports")


def main(outd):
    outd = Path(outd)
    outd.mkdir(parents=True, exist_ok=True)
    tmp = copy_tree()
    for d in ("tw_derive", "tw_gen", "tw_front"):
        sys.path.insert(0, str(tmp / d))
    import blocks
    import derive
    import gen
    import lang
    import space
    from problems import P
    eq, ok = {}, True
    missing = [k for k in P if not hasattr(blocks, k)]          # problems with no frontend form in blocks.py (data only in problems.py)
    for k, p in P.items():
        if k in missing:
            continue
        q = lang.translate(getattr(blocks, k))
        diff = {f: dict(problems=repr(p[f]), front=repr(q[f])) for f in p if p[f] != q[f]}
        extra = sorted(set(q) - set(p))
        sp, srcp = space_of(space, gen, derive, p)
        sq, srcq = space_of(space, gen, derive, q)
        same_space = sp == sq and srcp == srcq
        eqs_strip = p["eqs"].strip() == q["eqs"].strip()
        r = dict(exact=q == p and not extra, differing_fields=sorted(diff), diff=diff, extra_fields=extra,
                 tensor_order_same=list(p["tensors"]) == list(q["tensors"]), eqs_equal_after_strip=eqs_strip,
                 derive_render_identical=same_space, problems=sp, front=sq)
        ok &= (r["exact"] or (set(diff) <= {"eqs"} and eqs_strip)) and same_space and r["tensor_order_same"]
        eq[k] = r
        print(f"{k:15s} exact={r['exact']!s:5s} diff={sorted(diff)} derived={sp['derived']} rendered={sp['rendered']} identical={same_space}")
    wr = wrong_blocks(tmp)
    for k, r in wr.items():
        print(f"error {k:24s} ok={r['ok']}  {r['message']}")
    ok &= all(r["ok"] for r in wr.values())
    lc = line_counts(tmp)
    print("lines", lc)
    summary = dict(pass_=bool(ok), no_frontend_form=missing, python=sys.version.split()[0], tmp_copy=str(tmp), equality=eq, errors=wr, lines=lc,
                   sources_tested_copy={n: sha((tmp / n).read_text()) for n in ("tw_front/lang.py", "tw_front/blocks.py", "tw_front/test_front.py", "tw_gen/problems.py",
                                                                    "tw_gen/gen.py", "tw_derive/derive.py", "tw_derive/graph.py", "tw_derive/space.py")})
    summary["pass"] = summary.pop("pass_")
    (outd / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    shutil.rmtree(tmp)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
