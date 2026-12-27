"""Which derived form of every @block a kernel uses.  Nobody writes the names: tw_pick/pick.py measures the forms on a phone and writes picks/<architecture>.json, this module looks them up.

A record is found by   the equations of the block (translated problem, names and padding of its arguments included)  +  architecture  +  how the package is compiled
                       (BUILD of the schedule file: options of hexagon-clang, OFF: HexTile rules that are switched off)  +  the serial program that calls the block
and is valid for       the sizes between the smallest and the largest shape that was weighed, and the set of forms the rules derive now: when a rule changes what is derived for the
                       block (another form, another line of code), its record no longer counts.
No record, an old one, or a size outside: ChoiceError with the command that measures.  There is no default.

    choice.names(example, arch)            {block: variant}
    choice.options(example, arch)          options of hexagon-clang the kernel is compiled with
    choice.check_shape(example, arch, s)   the shape is inside what was measured
    with choice.given({block: variant}):   the picker and the tests: these names instead of the records
    with choice.any_variant():             the first legal variant of every block: for what does not depend on the variant"""
import ast
import contextlib
import dataclasses
import functools
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PICKS = HERE / "picks"
RULES = ("tw_front/lang.py", "tw_gen/gen*.py", "tw_gen/problem*.py", "tw_gen/spill.py", "tw_derive/*.py")          # what the code of a block follows from
_given = []


class ChoiceError(SystemExit):
    pass


def example_path(spec):
    """Resolve a Hexagon CLI argument without converting an explicit path to a bare operator name."""
    path = Path(spec)
    if path.parent == Path(".") and not path.is_file():
        path = ROOT / "examples/hexagon" / f"{path.stem}.py"
    if path.resolve().parent.parts[-2:] == ("examples", "ascend"):
        raise ChoiceError(f"{path}: expected a Hexagon example")
    return path


def sha(x): return hashlib.sha256((x if isinstance(x, str) else json.dumps(x, sort_keys=True)).encode()).hexdigest()[:16]


@contextlib.contextmanager
def given(names):
    _given.append(dict(names))
    try:
        yield
    finally:
        _given.pop()


def any_variant(): return given({None: "first"})


def _paths():
    for d in ("tw_derive", "tw_gen", "tw_kernel/steps"):
        if str(ROOT / d) not in sys.path:
            sys.path.insert(0, str(ROOT / d))


def _modules():
    _paths()
    import derive
    import gen
    import screen
    return derive, gen, screen


def formula(problem):
    """fingerprint of a translated @block"""
    plain = lambda x: {k: plain(v) for k, v in dataclasses.asdict(x).items()} if dataclasses.is_dataclass(x) else {str(k): plain(v) for k, v in x.items()} if isinstance(x, dict) \
        else [plain(v) for v in x] if isinstance(x, (list, tuple)) else x if isinstance(x, (str, int, float, type(None))) else str(x)
    return sha(plain(problem))


@functools.lru_cache(None)
def _forms(key, _problem):
    derive, gen, screen = _modules()
    p, out, seen = _problem.p, [], set()
    for d in screen.dedup(p, [d for d in derive.derive_variants(p)[0] if d["fits"]]):
        if screen.stack(p, d) > screen.D.STACK_EXPLICIT_MAX:
            continue
        try:
            v = gen.from_desc(d, p)
            text = gen.render(gen.Eqs(p), v)
        except AssertionError:                                     # a descriptor without a form in the renderer
            continue
        if text not in seen:
            seen.add(text)
            out.append((gen.name(v), d, v, text))
    return out


@functools.lru_cache(None)
def _every(key, _problem):
    derive, gen, _ = _modules()
    out = {}
    for d in derive.derive_variants(_problem.p)[0]:
        try:
            v = gen.from_desc(d, _problem.p)
        except AssertionError:                                     # a descriptor without a form in the renderer
            continue
        out.setdefault(gen.name(v), v)
    return out


def every(problem):
    """{name: variant} of all that is derived, also what forms() leaves out"""
    k = formula(problem)
    return _every(k, _Box(problem, k))


class _Box:                                                        # a problem dict as an argument of a cached function: equal when the fingerprints are
    def __init__(s, p, k): s.p, s.k = p, k
    def __hash__(s): return hash(s.k)
    def __eq__(s, o): return s.k == o.k


def forms(problem):
    """[(name, descriptor, variant, code)]: all legal forms of a block, one per different code, in the order of the derivation"""
    k = formula(problem)
    return _forms(k, _Box(problem, k))


def lacks(v, arch, options):
    """options of hexagon-clang without which this variant (gen.py) is known to compile wrong on arch, and that the package is not compiled with"""
    _paths()
    from device_hexagon import NEEDS_OPTIONS
    return [o for (field, value), need in NEEDS_OPTIONS.get(arch, {}).items() if v.get(field) == value for o in need if o not in options]


def first(example, problem, arch, data=None):
    """the first variant, in the order of the derivation, that is legal in the package of the example"""
    opts = build(example, arch, data)["options"]
    n = next((n for n, _, v, _ in forms(problem) if not lacks(v, arch, opts)), None)
    if n is None:
        raise SystemExit(f"{example}: no variant is derived for one of its blocks: {problem['eqs'].strip()}")
    return n


def forms_print(problem): return sha([[n, t] for n, _, _, t in forms(problem)])


@functools.lru_cache(None)
def rules_print():
    files = sorted({p for g in RULES for p in ROOT.glob(g)})
    return sha([[str(p.relative_to(ROOT)), p.read_text()] for p in files])


def _literal(example, name, default):
    import derived
    return derived.literal(example, name, default)


def build(example, arch, data=None):
    """how the package of an example is compiled: dict(options=(-mllvm options), off=(HexTile rules switched off))"""
    k = data or _literal(example, "KERNEL", {})
    get = lambda a, b: (k.get(a) or _literal(example, b, {})).get(arch, ())
    return dict(options=tuple(get("build", "BUILD")), off=tuple(get("off", "OFF")))


def options(example, arch, data=None):
    """the -mllvm options a package of this example is compiled with: BUILD, and those with which the chosen variants were right and fastest in the whole kernel (tw_pick/final.py)"""
    base = build(example, arch, data)["options"]
    more = {tuple(record(example, n, arch, p, data).get("package", ())) for n, p in problems_of(example).items()}
    if len(more) > 1:
        raise ChoiceError(f"{example}: the records of its blocks were not chosen together.  {_command(example, arch)}")
    return (*base, *(o for m in more for o in m if o not in base))


def build_key(b): return " ".join([*sorted(b["options"]), *(f"no:{x}" for x in sorted(b["off"]))]) or "plain"


def program(example):
    """fingerprint of what decides how often and with which sizes the blocks are called: the example without its @block functions, and the literals of the schedule file about loops"""
    tree = ast.parse(Path(example).read_text())
    drop = lambda f: isinstance(f, ast.FunctionDef) and any((d.func if isinstance(d, ast.Call) else d).id == "block" for d in f.decorator_list)
    body = [n for n in tree.body if not drop(n) and not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
    k = {a: b for a, b in _literal(example, "KERNEL", {}).items() if a not in ("build", "off")}
    return sha([ast.dump(ast.Module(body, [])), repr(k), *(repr(_literal(example, n, None)) for n in ("FUSE", "STREAM_DEPTH", "TWO_SLOTS"))])


def problems_of(example):
    _paths()
    import problems
    return {k: problems.lang.translate(b) for k, b in problems.blocks_of(Path(example).resolve()).items()}


@functools.lru_cache(None)
def _load(path, _stamp): return json.loads(Path(path).read_text())


def load(arch):
    f = PICKS / f"{arch}.json"
    return _load(str(f), f.stat().st_mtime_ns) if f.exists() else dict(rules=None, blocks={})


def _command(example, arch): return f"measure it: python -B tw_pick/pick.py {Path(example).stem} --arch {arch} --phone <serial>   (tw_pick/README.md)"


def record(example, block, arch, problem=None, data=None):
    """the record of one block, checked, or ChoiceError"""
    p = problem or problems_of(example)[block]
    who, how = f"{Path(example).name}: block {block} on {arch}", build_key(build(example, arch, data))
    x = load(arch)
    r = x["blocks"].get(formula(p), {}).get(how, {}).get(program(example))
    if r is None:
        near = x["blocks"].get(formula(p), {})
        why = "these equations have never been measured" if not near else f"measured, but not compiled as here ({how}); only {sorted(near)}" if how not in near else "measured, but in another serial program"
        raise ChoiceError(f"{who}: no variant is on record: {why}.  {_command(example, arch)}")
    if x["rules"] != rules_print() and r["forms"] != forms_print(p):              # the files differ: does the block notice?
        raise ChoiceError(f"{who}: the record is old: the rules derive other forms for it now.  {_command(example, arch)}")
    return r


def names(example, arch, data=None):
    """{block: variant} for every @block of an example"""
    P = problems_of(example)
    if _given and None in _given[-1]:
        return {n: first(example, p, arch, data) for n, p in P.items()}
    if _given:
        miss = [n for n in P if n not in _given[-1]]
        if miss:
            raise ChoiceError(f"{example}: no variant given for {miss}")
        return {n: _given[-1][n] for n in P}
    return {n: record(example, n, arch, p, data)["variant"] for n, p in P.items()}


def variant(example, block, arch):
    if _given and None in _given[-1]:
        return first(example, problems_of(example)[block], arch)
    if _given:
        if block not in _given[-1]:
            raise ChoiceError(f"{example}: no variant given for {block}")
        return _given[-1][block]
    return record(example, block, arch)["variant"]


def check_shape(example, arch, shape):
    """the sizes lie between those the choice was weighed on"""
    if _given:
        return
    for n, p in problems_of(example).items():
        for a, (lo, hi) in record(example, n, arch, p)["range"].items():
            if a in shape and not lo <= int(shape[a]) <= hi:
                raise ChoiceError(f"{Path(example).name}: {a} = {shape[a]} is outside {lo} .. {hi}, the sizes for which the variant of {n} was measured on {arch}.  "
                                  f"{_command(example, arch)} --shape {','.join(f'{k}={v}' for k, v in shape.items())}")


def compiled_wrong(example, arch, command):
    """'' or what is wrong with a command line of hexagon-clang for the kernel of the example: its -mllvm options against options(), -enable-xqf-gen=true of every package aside"""
    w = command.split()
    have = {b for a, b in zip(w, w[1:]) if a == "-mllvm"} - {"-enable-xqf-gen=true"}
    want = set(options(example, arch))
    return "" if have == want else f"{Path(example).stem} {arch}: compiled with {sorted(have) or 'no option'}, the record says {sorted(want) or 'no option'}"


if __name__ == "__main__":                                        # choice.py <example> <architecture>: the options, one per line; for the scripts that make packages
    print(*options(example_path(sys.argv[1]), sys.argv[2]), sep="\n")
