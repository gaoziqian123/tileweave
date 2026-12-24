"""The whole kernel of an example for every shape of its schedule file, with the plan of its solver.  Which generator an example goes to follows from what is in its files:
STEPS (stages in fixed order) -> outer/generate.py;  FORM_PRICES -> steps/generate.py;  PRICES + CAPACITY + TAG -> steps/lag_generate.py;  @matrix blocks -> steps/queue_generate.py;
else steps/ring_generate.py.

    for x in kernels(example, arch, shapes=None): x.tag, x.shape, x.text, x.entry, x.specs, x.params"""
import ast
import contextlib
import io
import json
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
for d in ("tw_front", "tw_derive", "tw_gen", "tw_kernel/outer", "tw_kernel", "tw_kernel/steps"):
    if str(ROOT / d) not in sys.path:
        sys.path.insert(0, str(ROOT / d))
import choice  # noqa: E402
import serial_front as F  # noqa: E402

tag = lambda s: "-".join(f"{k}{v}" for k, v in s.items())


def family(example):
    fields = {ast.unparse(n.targets[0]) for n in ast.parse(F.schedule_of(example).read_text()).body if isinstance(n, ast.Assign)} | \
             {n.name for n in ast.parse(F.schedule_of(example).read_text()).body if isinstance(n, ast.FunctionDef)}
    if "STEPS" in fields:
        return "outer"
    if "FORM_PRICES" in fields:
        return "step"
    if {"PRICES", "CAPACITY", "TAG"} <= fields and "DEPTHS" not in fields:
        return "lag"
    return "queue" if any(isinstance(n, ast.FunctionDef) and any(ast.unparse(d).startswith("matrix") for d in n.decorator_list) for n in ast.parse(Path(example).read_text()).body) else "ring"


def shapes_of(example):
    f = family(example)
    if f == "outer":
        import common as C
        import derived
        import to_solver as S
        sk, sweep = C.parse(example), derived.literal(example, "SWEEP", None)
        return [dict(zip(sk.shape, x)) for x in sweep] if sweep else S.shapes(sk)
    if f == "step":
        import program
        return [{program.length(example): n} for n in F.load(example, "step").SHAPES]
    m = F.load(example, "lag" if f == "lag" else "ring")
    return list(m.SHAPES)


def _plan(f, example, shape):
    """the plan of the solver: it does not depend on the variants, and it is the slow part"""
    if f == "outer":
        import common as C
        import records
        import to_solver as S
        with tempfile.TemporaryDirectory() as t:
            sk, b = C.parse(example), Path(t) / "blocks.json"
            b.write_text(json.dumps(records.records(example)))
            c, cont = S.calibration(None, sk)
            return S.Model(sk, C.load(b)).solve(c, cont, shape)
    if f == "step":
        import solve
        return solve.solve(str(example), list(shape.values()), top=1)["results"][0]["best"][0]
    import lag
    import ring
    return (lag if f == "lag" else ring).solve(example, [shape])["results"][0]["pick"]


def kernels(example, arch, shapes=None, plans=None):
    """plans: a dict that keeps the plans between calls"""
    example, plans, f = Path(example), {} if plans is None else plans, family(example)
    for shape in shapes or shapes_of(example):
        t = tag(shape)
        if t not in plans:
            with contextlib.redirect_stdout(io.StringIO()):
                plans[t] = _plan(f, example, shape)
        yield one(f, example, arch, shape, plans[t])


def one(f, example, arch, shape, plan):
    x = SimpleNamespace(tag=tag(shape), shape=shape, plan=plan, family=f)
    if f == "outer":
        import derived
        import records
        G = outer_module()
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            t = Path(t)
            (t / "blocks.json").write_text(json.dumps(records.records(example, arch)))
            for b, y in derived.code(example, arch).items():
                (t / f"{b}.py").write_text(y["source"])
            o = G.generate(example, t / "blocks.json", dict(plan, shape=shape), t, t / "k.py")
            x.text, x.entry, x.specs, x.params = (t / "k.py").read_text(), o.sk.kernel, o.specs(), {}
    elif f == "step":
        G = step_module()
        with tempfile.TemporaryDirectory() as t:
            g = G.generate(str(example), plan, Path(t) / "k.py", arch=arch)
            x.text = (Path(t) / "k.py").read_text()
        x.entry, x.params, st = g.m.ENTRY, dict(shape), g.m.STEP
        dim = lambda d: int(shape.get(d, d))
        x.specs = {k: dict(shape=[dim(d[0]) for d in n.dims], dtype=n.dtype) for k, n in st.tensors.items()}
    else:
        import lag_generate
        import queue_generate
        import ring_generate
        x.text, p = dict(lag=lag_generate, queue=queue_generate, ring=ring_generate)[f].generate(example, plan, shape, arch)
        x.entry, x.specs, x.params = p["entry"], p["tensor_specs"], p["specializations"]
    x.functions = functions(example, arch)
    return x


def functions(example, arch):
    """{function of a block's code: @block}, the forms written around a block (derived.py) included"""
    import derived
    out = {}
    for q, p in choice.problems_of(example).items():
        text = derived.render(p, choice.variant(example, q, arch))
        fn = re.search(r"def (\w+)\(", p["signature"])[1]
        out.update({f: q for f in [*re.findall(r"^def (\w+)\(", text, re.M), *(f"{fn}_{x}" for x in ("stream", "span", "any", "parts"))]})
    return out


def _module(name, path):
    import importlib.util
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def outer_module(): return _module("outer_generate", ROOT / "tw_kernel/outer/generate.py")          # both files are called generate.py
def step_module(): return _module("step_generate", ROOT / "tw_kernel/steps/generate.py")
