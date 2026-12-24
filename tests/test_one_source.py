"""One source per operator: examples/<case>.py.  Scans the tree, runs nothing.
  kernels     no function with an @H.worker / @H.prim_func / @H.inline decorator in any Python file: such code exists only as text that a generator writes
  schedules   the tool-side files hold numbers, names and shapes: a string is a name, a number or arithmetic on names; no HexTile, no signature, no statement
  generators  the modules that derive, solve and generate name no operator and no block of an example
  variants    nobody names the variant of a block: no string in a Python file is such a name, the schedule files have no table for them, and tw_kernel/picks/ has nothing but what
              tw_pick/pick.py writes (which variant a block uses is measured, tw_kernel/choice.py looks it up)
  loops       pieces of HexTile of several lines inside a generator are loop forms written by hand; the ones that exist are listed in FORMS, a new one fails here
usage: python -B tests/test_one_source.py          exit 0 when everything passes"""
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OLD = {"tw_opt/kernels.py", "tw_opt/export.py"}      # name operators; no generator imports them (checked), calib/predict.py uses the first
FORMS = {("tw_kernel/common.py", "WAIT"), ("tw_kernel/derived.py", "PARTS"), ("tw_kernel/derived.py", "STREAM"), ("tw_kernel/derived.py", "SPAN")}
GENERATORS = [p for p in (*(ROOT / "tw_derive").glob("*.py"), *(ROOT / "tw_front").glob("*.py"), ROOT / "tw_gen/gen.py", ROOT / "tw_gen/problems.py",
              *(ROOT / "tw_kernel" / x for x in ("common.py", "records.py", "derived.py", "to_solver.py", "check.py", "outer/generate.py")),
              *(p for p in (ROOT / "tw_kernel/steps").glob("*.py")), *(ROOT / "tw_opt").glob("*.py")) if str(p.relative_to(ROOT)) not in OLD]
rel = lambda p: str(p.relative_to(ROOT))


def docstrings(tree):
    return {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}


def texts(tree, skip=None):
    """[(line, string)] without the docstrings"""
    skip = docstrings(tree) if skip is None else skip
    return [(n.lineno, n.value) for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in skip]


def plain(s):
    """a name, words, a number, or arithmetic on names and numbers"""
    if re.fullmatch(r"[\w .\-]*", s):
        return not re.search(r"\bH\.\w", s)
    try:
        t = ast.parse(s, mode="eval").body
    except SyntaxError:
        return False
    ok = (ast.Name, ast.Constant, ast.BinOp, ast.UnaryOp, ast.IfExp, ast.Compare, ast.operator, ast.unaryop, ast.cmpop, ast.expr_context)
    return all(isinstance(n, ok) or isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("ceildiv", "align_up", "min", "max") and not n.keywords for n in ast.walk(t))


def named(s):
    """is this string the name of a variant (tw_gen/gen.py name)?"""
    return bool(re.fullmatch(r"[a-z][RP]{1,2}b\d+u\d+\w*|cb\d+u\d+[a-z]h?|tr(w|\d+)[a-z]s?|v[to]|m[a-z]{2}b\d+[a-z]?", s))


def picked_by_hand(trees):
    out = [f"{rel(p)}:{line}: names the variant {w}" for p, t in trees.items() if rel(p) != "tests/test_one_source.py" for line, s in texts(t) for w in re.split(r"[^\w]+", s) if named(w)]
    for p, t in trees.items():
        if p.parent.name == "schedules":
            keys = [k.value for n in ast.walk(t) if isinstance(n, ast.Dict) for k in n.keys if isinstance(k, ast.Constant)] + [k.arg for n in ast.walk(t) if isinstance(n, ast.Call) for k in n.keywords]
            out += [f"{rel(p)}: {x}: a place for names of variants is back" for x in ("VARIANTS", "PICKS") if any(ast.unparse(n.targets[0]) == x for n in t.body if isinstance(n, ast.Assign))]
            out += [f"{rel(p)}: {x!r}: a place for names of variants is back" for x in ("blocks", "variants", "variant") if x in keys]
    need = {"variant", "forms", "range", "us", "fastest_us", "measured", "example", "block", "date"}
    for f in sorted((ROOT / "tw_kernel/picks").iterdir()):
        d = json.loads(f.read_text()) if f.suffix == ".json" else {}
        rows = [r for x in d.get("blocks", {}).values() for y in x.values() for r in y.values()]
        out += [f"{rel(f)}: not a file of tw_pick/pick.py"] if "tw_pick/pick.py" not in d.get("note", "") or not rows else []
        out += [f"{rel(f)}: {r.get('example')} {r.get('block')}: no measurement behind this record" for r in rows if need - set(r) or not 0 < r["fastest_us"] <= r["us"] or r["measured"] < 1]
    return out


def names_of_examples():
    ops, blocks = set(), set()
    for p in (ROOT / "examples").glob("*.py"):
        ops.add(p.stem)
        blocks |= {n.name for n in ast.parse(p.read_text()).body if isinstance(n, ast.FunctionDef)} - {p.stem}
    return ops, blocks


def main():
    bad = []

    def report(what, found):
        print(f"{what:12s} {'ok' if not found else 'BAD'}")
        for x in found:
            print("   ", x)
        bad.extend(found)
    files = [p for p in ROOT.rglob("*.py") if "__pycache__" not in p.parts]
    trees = {p: ast.parse(p.read_text()) for p in files}
    found = []
    for p, t in trees.items():
        for n in ast.walk(t):
            if isinstance(n, ast.FunctionDef) and any(re.match(r"H\.(worker|prim_func|inline)\b", ast.unparse(d)) for d in n.decorator_list):
                found.append(f"{rel(p)}:{n.lineno}: HexTile function {n.name}")
    report("kernels", found)
    found = [f"{rel(p)}:{line}: {s[:80]!r}" for p, t in trees.items() if p.parent.name == "schedules" for line, s in texts(t) if not plain(s)]
    found += [f"the rule lets {s!r} through" for s in ("X: H.Tensor, workers=6", "H.dma_lean_queue()", "for x in y: z()", "x = 1", "f(tid, b)", "a[0:4]") if plain(s)]
    report("schedules", found)
    ops, blocks = names_of_examples()
    found = [f"{rel(p)}:{line}: {s!r}" for p in GENERATORS for line, s in texts(trees[p]) if s in ops | {b for b in blocks if len(b) > 2}]              # one and two letters are names of anything
    for x in sorted(OLD):
        stem = Path(x).stem
        found += [f"{rel(p)} imports {x}" for p, t in trees.items() if rel(p) not in OLD | {"calib/predict.py"} for n in ast.walk(t)
                  if isinstance(n, ast.Import) and any(a.name.split(".")[-1] == stem for a in n.names) or isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[-1] == stem
                  or isinstance(n, ast.ImportFrom) and any(a.name == stem for a in n.names) and "tw" in (n.module or "tw")]
    report("generators", found)
    found = picked_by_hand(trees)
    found += [f"the rule does not know {s!r}" for s in ("kRRb4u1nt", "nRb2u2twdk", "nRb32u1t_z", "cb4u1t", "tr32ts", "vt", "mnpb4w", "mdrb4") if not named(s)]
    report("variants", found)
    found, seen = [], set()
    for p in GENERATORS:
        for st in trees[p].body:
            name = ast.unparse(st.targets[0]) if isinstance(st, ast.Assign) else getattr(st, "name", "?")
            for line, s in texts(st, docstrings(trees[p])):
                if len(re.findall(r"\bH\.\w+", s)) > 1 and s.count("\n") > 2:
                    seen.add((rel(p), name))
    found = [f"{a}: {b}: a new hand-written form" for a, b in sorted(seen - FORMS)] + [f"{a}: {b} is gone, take it off the list" for a, b in sorted(FORMS - seen)]
    report("loops", found)
    report("folders", ["reference/: a folder of hand-written kernels is back"] if (ROOT / "reference").exists() else [])
    print("PASS" if not bad else f"FAIL: {len(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
