"""An example file holds formulas and the serial program that joins them, nothing else: only the words below, the functions of the file itself, and no hardware names, neither
in the code nor in the comments.  The list is fixed here; a new word needs a meaning in mathematics and more than one operator that uses it.
usage: python -B tests/test_words.py          exit 0 when every example passes and every wrong file is refused"""
import ast
import io
import re
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MATH = {"exp", "exp2", "log", "sqrt", "rsqrt", "relu", "min", "max", "where", "sum_i", "max_i", "cumsum_i", "sum_j", "max_j", "min_j", "tril", "inverse",       # functions
        "zeros", "concat", "f16", "f32"}                                         # a matrix of zeros, two matrices below each other, conversion to a type
PROGRAM = {"each", "steps", "prev"}                                              # loops one by one / piece by piece, the value of the turn before
AXES = {"rows", "cols", "scalar"}                                                # lengths of i and j, a further index
DECORATORS = {"kernel", "block", "vector", "matrix", "transfer", "main"}         # the last four: which kind of step a composition is (kept, user 2026-12-22)
NOTES = {"block": {"falling"}, "steps": {"within", "grid"}}                      # keywords
FORMATS = {"Row", "Tile", "Vec", "Diag", "State"}                                # how a value is stored (kept, user 2026-12-22)
CONSTANTS = {"log2e", "inf", "I", "i", "j"}
IMPORTS = {"__future__": {"annotations"}, "lang": MATH | AXES | DECORATORS - {"kernel"} | FORMATS, "serial_lang": PROGRAM | {"kernel"}}
HARDWARE = r"hmx|hvx|vtcm|tcm|dma|ddr|dsp|htp|npu|gpu|cpu|simd|hexagon|hextile|tilelang|snapdragon|scratchpad|cache|prefetch|thread|worker|qf16|qf32|qfloat|onchip|on-chip"
NODES = (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Assign, ast.For, ast.Call, ast.keyword, ast.Name, ast.Constant, ast.Subscript, ast.Slice, ast.Tuple, ast.List, ast.Dict,
         ast.BinOp, ast.UnaryOp, ast.Compare, ast.Attribute, ast.ImportFrom, ast.alias, ast.expr_context, ast.operator, ast.unaryop, ast.cmpop)


def check(text):
    """[message]"""
    bad, tree = [], ast.parse(text)
    say = lambda n, m: bad.append(f"line {getattr(n, 'lineno', '?')}: {m}")
    own = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    formats = {id(y) for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) for a in n.args.args if a.annotation for y in ast.walk(a.annotation)}
    formats |= {id(y) for n in ast.walk(tree) if isinstance(n, ast.BinOp) and isinstance(n.op, ast.RShift) for y in ast.walk(n.right)}
    for n in ast.walk(tree):
        if not isinstance(n, NODES):
            say(n, f"{type(n).__name__} is not part of a formula or of the serial program")
        if isinstance(n, ast.FunctionDef):
            names = [d.func.id if isinstance(d, ast.Call) and isinstance(d.func, ast.Name) else d.id if isinstance(d, ast.Name) else ast.unparse(d) for d in n.decorator_list]
            if len(names) != 1 or names[0] not in DECORATORS:
                say(n, f"{n.name}: one decorator of {sorted(DECORATORS)}, not {names}")
        if isinstance(n, ast.ImportFrom) and (n.module not in IMPORTS or {a.name for a in n.names} - IMPORTS[n.module]):
            say(n, f"`{ast.unparse(n)}`")
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Attribute):
                if f.attr != "cols" or id(n) not in formats:
                    say(n, f"the method .{f.attr}(..)")
            elif not isinstance(f, ast.Name) or f.id not in MATH | PROGRAM | AXES | DECORATORS | own:
                say(n, f"the function {ast.unparse(f)}(..)")
            elif {k.arg for k in n.keywords} - NOTES.get(f.id, set()):
                say(n, f"{f.id}: the argument {sorted({str(k.arg) for k in n.keywords} - NOTES.get(f.id, set()))}")
        elif isinstance(n, ast.Attribute) and n.attr not in ("T", "cols"):
            say(n, f".{n.attr}")
    for t in tokenize.generate_tokens(io.StringIO(text).readline):
        for w in re.findall(rf"(?<![a-z])(?:{HARDWARE})(?=s?(?![a-z]))", t.string.lower()) if t.type in (tokenize.NAME, tokenize.COMMENT, tokenize.STRING) else []:
            bad.append(f"line {t.start[0]}: `{w}` in `{t.string.strip()[:60]}`: a name of the hardware")
    return bad


WRONG = {"a hardware name in a function": ("def fetch_kv(", "def dma_kv("), "a hardware name in a comment": ("# V rows", "# VTCM: V rows"), "another function": ("sum_i(ps)", "hmx_sum(ps)"),
         "a call into a library": ("exp2(cs - m)", "H.exp2(cs - m)"), "another decorator": ("@transfer\n", "@worker\n"), "a kernel detail in a decorator": ('@block\ndef fad_exp', '@block(temp=("t", 4))\ndef fad_exp'),
         "a premise that the serial program proves": ('@block\ndef fad_exp', '@block(le=[("cs", "m")])\ndef fad_exp'),
         "another import": ("from serial_lang import", "from tilelang import"), "a loop word that is not general": ("in each(KVH)", "in heads(KVH)"),
         "code that is no formula": ("    cs = s ", "    if s: pass\n    cs = s "), "hand-written code": ("exp2(cs - m)", 'handwritten("x.c")(cs - m)')}


def main():
    bad = []
    for f in sorted((ROOT / "examples").glob("*.py")):
        m = check(f.read_text())
        print(f"{f.name:28s} {'ok' if not m else 'BAD'}")
        for x in m:
            print("   ", x)
        bad += [f.name] if m else []
    base = (ROOT / "examples/fa_decode.py").read_text()
    for what, (a, b) in WRONG.items():
        assert a in base, a
        m = check(base.replace(a, b))
        print(f"refused: {what:34s} {'ok' if m else 'BAD, accepted'} {m[0] if m else ''}")
        bad += [] if m else [what]
    print("PASS" if not bad else f"FAIL {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
