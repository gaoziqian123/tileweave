"""Which derived variant every @block of an example uses: found by measuring, written to tw_kernel/picks/<architecture>.json (tw_kernel/choice.py looks it up).  Nobody names a variant.

    python -B tw_pick/pick.py <example ..> --arch v79|v81 --phone <serial> [--shape M=960,N=2048,K=2048 ..] [--work DIR] [--jobs N] [--keep 20] [--sample 0] [--all] [--until STEP]

plan      the kernel of every shape (SWEEP / SHAPES of the schedule file) with any legal variant; its outer code is followed to see how it calls the blocks (calls.py)
screen    all legal variants of every block, one per different code; the time model (weights-<architecture>.json, fitted on what was measured on that phone) keeps the --keep fastest,
          before anything is compiled.  --sample of the others, drawn with a fixed seed, can be measured too, to check the model.  No weights yet, or --all: every variant is measured
build     one small program per variant and call (bench.py): HexTile -> C -> object file with the options of the package.  The same program in several examples is made and measured once
phone     right or wrong (NMSE on the operator's normal and stress inputs), and the time (phone.py, runner/)
choose    time of a shape = sum of calls x time of a call; geometric mean over the shapes; the fastest, and among those within --tie the one with the least memory, then the first derived.
          The C of the one that is chosen is also run by gcc on this machine, which sees what a phone does not (writes beside a buffer, two threads at one place, a changed input);
          if that finds something the next one is taken.  No times from there
together  the whole kernel of every shape is made with the chosen variants; blocks that do not fit into one function together get variants with less stack (class Together)
A variant that fails anywhere, for whatever reason (does not compile within --limit seconds, stack, wrong numbers, takes the DSP down), is out.  A block of which nothing is left is an error.
Every step keeps its results in --work and goes on from there.  $TW_PICK_RUN: a command  <package directory> <serial>  that runs run.sh of the package where the phone is (default: here)."""
import argparse
import ast
import hashlib
import inspect
import itertools
import json
import math
import os
import pickle
import random
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "tw_kernel")]
sys.dont_write_bytecode = True
import bench as B  # noqa: E402
import choice  # noqa: E402
import final  # noqa: E402
import ops  # noqa: E402
import whole as KN  # noqa: E402

SEED, CORE = 20261223, 2112000000
sha = lambda *x: hashlib.sha256("\0".join(map(str, x)).encode()).hexdigest()[:16]
INPUTS = sha(*[(ROOT / f).read_text() for f in ("tw_pick/cases.py", "tw_gen/formulas.py")])      # what the inputs of a block are made by
geo = lambda v: math.exp(sum(map(math.log, v)) / len(v))


def keep(path, make):
    """the pickled result of a step"""
    if not path.exists():
        x = make()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".tmp").write_bytes(pickle.dumps(x))
        path.with_suffix(".tmp").rename(path)
    return pickle.loads(path.read_bytes())


# ---- plan
def sources(example, arch, q, fn):
    """variant -> source of the function `fn` that the outer code calls for block q; a variant that the place or the package cannot take raises SystemExit"""
    import derived
    opts = choice.build(example, arch)["options"]
    P = choice.problems_of(example)
    with choice.any_variant():
        W = [w for k, _, w in derived.writers(example, arch).values() if k == q] if KN.family(example) == "outer" else []
    P = P[q]
    def make(v):
        derived.options(P, v, arch, opts, f"{q}")
        for w in [*W, lambda v: derived.render(P, v)]:
            t = w(v)
            if f"def {fn}(" in t:
                return t
        raise SystemExit(f"{fn}: no text with this function")
    return make


def plan_shape(example, arch, shape):
    import calls as K
    with choice.any_variant():
        x = next(KN.kernels(example, arch, [shape]))
    return x.tag, K.calls(x.text, x.functions, x.specs, x.params), x.plan


def plan(example, found):
    """found: [(shape, {call: how often}, plan)] -> {block: dict(calls, weights)}"""
    import cases
    P, per, out = choice.problems_of(example), {}, {}
    for tag, cs, _ in found:
        for c, n in cs.items():
            per.setdefault(c.block, {}).setdefault(tag, {})[c] = n
    for q, p in P.items():
        if q not in per:
            raise SystemExit(f"{example}: block {q} is never called")
        block = lambda c, p=p: cases.Block(p, c)
        size = lambda c: (lambda b: max(1, b.rows) * max(1, b.cols))(block(c))
        beside = lambda c: (lambda b: [list(b.given).index(k) for k in b.beside()])(block(c))
        cs, w = B.choose(per[q], size, beside)
        more = [c for c in B.short(cs[0], list(block(cs[0]).given), p["axes"].get("j") or (None, None, 1)) if c not in cs]
        cs, w = [*cs, *more], {k: [*v, *[0.0] * len(more)] for k, v in w.items()}
        out[q] = dict(calls=cs, weights=w)
    return out


def features(p, d, call):
    """(features of screen.py, bytes of memory of a variant) for one call"""
    _, _, screen = choice._modules()
    import cases
    b = cases.Block(p, call)
    env = {k: v for k, v in b.num.items()}
    f = screen.features(p, d, (b.rows, b.cols, b.room, env) if d.get("rowsplit") else (b.rows, b.cols, b.room), threads=1 if call.how in ("own", "main") else 6)
    return [float(x) for x in f], int(screen.scratch(p, d, b.room) + screen.stack(p, d))


def survey_block(example, arch, q, x):
    """every variant of a block with its features, or why it cannot be used here"""
    p = choice.problems_of(example)[q]
    src = {c.fn: sources(example, arch, q, c.fn) for c in x["calls"]}
    x = dict(x, forms={}, refused={}, formula=choice.formula(p), print=choice.forms_print(p))
    for n, d, _, _ in choice.forms(p):
        try:
            texts = {f: m(n) for f, m in src.items()}
            fs = [features(p, d, c) for c in x["calls"]]
            ns = [ops.count(B.program(c, texts[c.fn], n)) for c in x["calls"]]
        except (SystemExit, AssertionError) as e:
            x["refused"][n] = str(e)[:300]
            continue
        x["forms"][n] = dict(texts=texts, features=[f for f, _ in fs], counts=ns, memory=max(m for _, m in fs))
    return x


def survey(todo, arch, jobs):
    """todo: [(example, shapes)] -> [({block: calls, weights, variants}, {shape: plan of the outer solver})]"""
    with ProcessPoolExecutor(jobs) as x:
        fs = [[x.submit(plan_shape, e, arch, s) for s in shapes] for e, shapes in todo]
        found = [[f.result() for f in f_] for f_ in fs]
        blocks = [plan(e, f) for (e, _), f in zip(todo, found)]
        fs = [{q: x.submit(survey_block, e, arch, q, b) for q, b in bs.items()} for (e, _), bs in zip(todo, blocks)]
        return [({q: f.result() for q, f in f_.items()}, {tag: p for tag, _, p in f}) for f_, f in zip(fs, found)]


# ---- screen
def weights(arch):
    f = HERE / f"weights-{arch}.json"
    return json.loads(f.read_text()) if f.exists() else None


def total(x, t):
    """{shape: us} from the time per call"""
    return {s: sum(n * u for n, u in zip(w, t) if n) for s, w in x["weights"].items()}


def screened(x, w, most, extra, name):
    """(kept, sampled) variants of a block"""
    if not w:
        return list(x["forms"]), []
    _, _, screen = choice._modules()
    known = w["weights"]
    other = float(np.median([v for k, v in known.items() if v and k[0] == "@"]))       # an operation that no measured block has
    time_ = lambda f, c: max(1e-6, sum(known[k] * v for k, v in zip(screen.FEATS, f)) + sum(known.get("@" + k, other) * v for k, v in c.items()))
    t = {n: geo(list(total(x, [time_(*y) for y in zip(f["features"], f["counts"])]).values())) for n, f in x["forms"].items()}
    order = sorted(t, key=t.get)
    rest = order[most:]
    return order[:most], random.Random(f"{SEED} {name}").sample(rest, min(extra, len(rest)))


# ---- build
def points(example, arch, blocks, use, limit):
    """[dict(key, cid, id, example, block, variant, call number, text, bufs)].  pid: the program; key: with its compile options; cid: equations, sizes, buffers, limit; id: program on those inputs"""
    opts = choice.build(example, arch)
    out = []
    for q, x in blocks.items():
        for n in use[q]:
            for k, c in enumerate(x["calls"]):
                text = B.program(c, x["forms"][n]["texts"][c.fn], n)
                bufs = [(b[0], math.prod(b[1]) * b[5], b[2]) for b in B.buffers(c, n)]
                pid, cid = sha(text, opts["off"]), sha(x["formula"], repr(c._replace(block="")), bufs, limit, INPUTS)
                out.append(dict(pid=pid, cid=cid, id=sha(pid, cid), key=sha(pid, opts["options"]), example=str(example), block=q, variant=n, call=k, text=text, bufs=bufs, limit=limit))
    return out


def stack_of(gen):
    """bytes that the vectors of the function with the block take of a stack (the storage plan of HexTile)"""
    w = json.loads((gen / "lowering-manifest.json").read_text())["workspace"]
    return max(f["compiler_owned_stack_payload_bytes"] for f in w.values())


def build(job):
    """(key, None or why there is no object file)"""
    import phone
    key, pid, text, off, options, arch, work, limit = job
    c, d = work / "c" / f"{pid}.c", work / "c" / f"{key}.w"
    try:
        if not c.exists():
            g = B.compile_c(text, d, off, limit)
            c.with_suffix(".stack").write_text(str(stack_of(g.parent)))
            shutil.copy(g, c.with_suffix(f".{key}"))
            c.with_suffix(f".{key}").rename(c)
        phone.Kit(arch).object(key, c, options, work / f"o-{arch}", limit)
        return key, None
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        return key, f"{type(e).__name__}: {e}"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def built(pts, arch, work, jobs, limit):
    """{key: why it cannot be built} of all programs that cannot"""
    log = work / f"not-built-{arch}.json"
    bad, todo = json.loads(log.read_text()) if log.exists() else {}, []
    (work / "c").mkdir(parents=True, exist_ok=True)
    (work / f"o-{arch}").mkdir(parents=True, exist_ok=True)
    for p in {p["key"]: p for p in pts}.values():
        if p["key"] not in bad and not (work / f"o-{arch}" / f"{p['key']}.o").exists():
            o = choice.build(p["example"], arch)
            todo.append((p["key"], p["pid"], p["text"], o["off"], o["options"], arch, work, limit))
    todo.sort(key=lambda t: -len(t[2]))                                        # the long ones first
    with ProcessPoolExecutor(jobs, initializer=B.hextile) as x:
        for n, f in enumerate(as_completed([x.submit(build, t) for t in todo])):
            key, why = f.result()
            if why:
                bad[key] = why
            if (n + 1) % 200 == 0 or n + 1 == len(todo):
                print(f"  built {n + 1} of {len(todo)}", flush=True)
    log.write_text(json.dumps(bad, indent=1) + "\n")
    return bad


# ---- right or wrong on this machine
def taken(example, work):
    """the file with the inputs of all calls of the blocks of an example (cases.py)"""
    return work / f"taken-{Path(example).stem}-{sha((HERE / 'cases.py').read_text(), (ROOT / 'tw_gen/formulas.py').read_text(), Path(example).read_text())}.pkl"


def take(examples, work, jobs, n=8):
    """makes those files, the kinds of input of an example divided over n processes"""
    import cases
    todo = [e for e in dict.fromkeys(examples) if not taken(e, work).exists()]
    if todo:
        with ProcessPoolExecutor(jobs) as x:
            fs = {e: [x.submit(cases.taken, e, (k, n)) for k in range(n)] for e in todo}
            for e in todo:
                f = taken(e, work)
                f.with_suffix(".tmp").write_bytes(pickle.dumps(cases.merged([y.result() for y in fs[e]])))
                f.with_suffix(".tmp").rename(f)


def check(job):
    """(id, {input: NMSE}, [what is wrong])"""
    import cases
    p, call, cdir, kept = job
    d = Path(cdir) / f"{p['id']}.g"
    d.mkdir(exist_ok=True)
    try:
        block, loads = cases.loads(choice.problems_of(p["example"])[p["block"]], call, pickle.loads(kept.read_bytes())[p["block"]], 2)
        bad, worst = B.Host(Path(cdir) / f"{p['pid']}.c", block, call, p["variant"], d).check(B.initial(block, loads), p["limit"])
    except (RuntimeError, AssertionError, OSError) as e:
        bad, worst = [f"{type(e).__name__}: {e}"], {}
    shutil.rmtree(d, ignore_errors=True)
    return p["id"], worst, bad


class Checks:
    """what gcc said, by program and inputs; kept in the work folder"""
    def __init__(s, work, jobs):
        s.work, s.jobs, s.log, s.done, s.ran = work, jobs, work / "host.jsonl", {}, 0
        s.code = sha(*[(HERE / f).read_text() for f in ("bench.py", "cases.py")], *[f.read_text() for f in sorted((ROOT / "tw_gen/host").rglob("*.[ch]"))], (ROOT / "tw_gen/formulas.py").read_text())
        for l in s.log.read_text().splitlines() if s.log.exists() else ():
            r = json.loads(l)
            if r["code"] == s.code:
                s.done[r["id"]] = r

    def run(s, ps):
        """ps: [(point, call)]"""
        ps = list({p["id"]: (p, c) for p, c in ps if p["id"] not in s.done}.values())
        s.ran += len(ps)
        take([p["example"] for p, _ in ps], s.work, s.jobs)
        with ProcessPoolExecutor(s.jobs) as x, open(s.log, "a") as f:
            for i, worst, bad in x.map(check, [(p, c, str(s.work / "c"), taken(p["example"], s.work)) for p, c in ps]):
                s.done[i] = dict(id=i, code=s.code, nmse=worst, wrong=bad)
                f.write(json.dumps(s.done[i]) + "\n")


# ---- phone
def inputs(job):
    import cases
    p, call, kept = job
    b, loads = cases.loads(choice.problems_of(p["example"])[p["block"]], call, pickle.loads(kept.read_bytes())[p["block"]], 1)
    names = list(b.given)
    return p["cid"], ([(names[int(n[6:])], e, dt) for n, e, dt in p["bufs"]], B.initial(b, loads))


def package(ps, arch, work, out, jobs):
    """ps: [(point, call)] -> package directory"""
    import phone
    take([p["example"] for p, _ in ps], work, jobs)
    with ProcessPoolExecutor(jobs) as x:
        calls = dict(x.map(inputs, [(p, c, taken(p["example"], work)) for p, c in {p["cid"]: (p, c) for p, c in reversed(ps)}.values()]))
    return phone.Kit(arch).package([(p["id"], p["cid"], p["key"], work / f"o-{arch}" / f"{p['key']}.o") for p in {p["id"]: p for p, _ in ps}.values()], calls, out, jobs)


def run(out, serial):
    n, libs = int(os.environ.get("PROCESSES", 3)), (out / "pkg/libs.txt").read_text().split()
    if all((f := out / f"out/{l}-{k + 1}.txt").exists() and "pick_done" in f.read_text() for l in libs for k in range(n)):
        return                                                                 # every process of every library has ended: measured before
    cmd = os.environ.get("TW_PICK_RUN")
    q = subprocess.run([*cmd.split(), str(out), serial] if cmd else ["bash", str(out / "run.sh"), serial])
    if q.returncode:
        raise SystemExit(f"the phone run stopped (exit {q.returncode}); start the same command again, it goes on from there")


def measured(out, limit_of):
    """{point id: [judged results, one per process]}"""
    import phone
    res = {}
    for f in sorted((out / "out").glob("*.jsonl")):
        for l in f.read_text().splitlines():
            try:
                p = json.loads(l.replace("1e999", "Infinity"))
            except ValueError:                                                # the process ended inside this line
                continue
            if p["id"] in limit_of:
                res.setdefault(p["id"], []).append(phone.judge(p, limit_of[p["id"]], CORE))
    return res


# ---- choose
def choose(x, q, us, tie):
    """us: {variant: [us per call]} of the variants that are right -> (variant, table)"""
    order, t = list(x["forms"]), {n: total(x, v) for n, v in us.items()}
    g = {n: geo(list(v.values())) for n, v in t.items()}
    best = min(g.values())
    near = [n for n in g if g[n] <= best * (1 + tie)]
    return min(near, key=lambda n: (x["forms"][n]["memory"], order.index(n))), g


def record(example, arch, shapes, x, variant, g, about):
    f = choice.PICKS / f"{arch}.json"
    d = json.loads(f.read_text()) if f.exists() else dict(blocks={})
    d = dict(note="written by tw_pick/pick.py from times measured on a phone; do not edit", rules=choice.rules_print(), blocks=d["blocks"])
    r = dict(variant=variant, forms=x["print"], range={k: [min(s[k] for s in shapes), max(s[k] for s in shapes)] for k in shapes[0]}, us=round(g[variant], 4), fastest_us=round(min(g.values()), 4), measured=len(g), **about)
    d["blocks"].setdefault(x["formula"], {}).setdefault(choice.build_key(choice.build(example, arch)), {})[choice.program(example)] = r
    d["blocks"] = dict(sorted(d["blocks"].items()))
    f.parent.mkdir(exist_ok=True)
    f.with_suffix(".tmp").write_text(json.dumps(d, indent=1) + "\n")
    f.with_suffix(".tmp").rename(f)


# ---- the blocks of one kernel together
INSIDE = "one large function: "


def whole(job):
    """None, or (blocks, message): the whole kernel of a shape with these variants does not become C, or (unless `loose`) not every region the generator marked with H.outline() is a C
    function of its own: HexTile puts values that do not fit on the stack in DDR, and a function with such a value keeps all its regions inside, one large function with one register allocation"""
    example, arch, shape, plan, names, d, loose = job
    d = Path(d)
    with choice.given(names):
        x = next(KN.kernels(example, arch, [shape], {KN.tag(shape): plan}))
    try:
        c = B.compile_c(x.text, d, choice.build(example, arch)["off"], 600, x.entry, x.specs, x.params).read_text()
        fns = [f for f in ast.parse(x.text).body if isinstance(f, ast.FunctionDef)]
        marks = {f.name: n for f in fns if (n := sum(isinstance(w, ast.With) and "H.outline()" in map(ast.unparse, (i.context_expr for i in w.items)) for w in ast.walk(f)))}
        made = len(set(re.findall(r"\b\w+_outline_\d+(?=\()", c)))
        if loose or made >= sum(marks.values()):
            return None
        return calls_of(x.text, next(iter(marks)), x.functions), f"{INSIDE}{made} of {sum(marks.values())} H.outline() regions are functions"
    except RuntimeError as e:
        m = re.findall(r"(\w+?)(?:_\d+)?: stage=", str(e))
        return calls_of(x.text, m[-1] if m else None, x.functions), str(e).splitlines()[-1]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def calls_of(text, name, functions):
    """{block: how often its code stands in the function `name`} (or, without a function of this name, in the whole kernel)"""
    fns, out = {f.name: f for f in ast.parse(text).body if isinstance(f, ast.FunctionDef)}, {}
    def walk(f):
        for c in ast.walk(f):
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id in fns:
                if c.func.id in functions:
                    out[functions[c.func.id]] = out.get(functions[c.func.id], 0) + 1
                else:
                    walk(fns[c.func.id])
    for n, f in fns.items():
        if name == n or name not in fns and n not in functions:
            walk(f)
    return out


class Together:
    """The code of all blocks that a thread runs stands in one function and shares its stack.  A variant that is fine alone may not fit beside the others: then HexTile refuses the
    kernel.  The variants of that function are exchanged for ones that need less stack, those first that cost the least time per byte, until every shape compiles.  Then every exchanged
    block gets its first variant back, the one that saves the most time first, where the kernel still compiles: not all of them were in the way."""
    def __init__(s, arch, work, jobs): s.arch, s.work, s.jobs, s.changed, s.loose = arch, work, jobs, {}, set()

    def refused(s, todo):
        """todo: [(example, shapes, plans, names)] -> per example None or the first complaint and the shape it is about"""
        with ProcessPoolExecutor(s.jobs, initializer=B.hextile) as x:
            fs = [[x.submit(whole, (e, s.arch, a, plans[KN.tag(a)], names, str(s.work / f"whole-{e.stem}-{k}"), e in s.loose)) for k, a in enumerate(shapes)] for e, shapes, plans, names in todo]
            return [next(((*r, a) for a, r in zip(shapes, [f.result() for f in f_]) if r), None) for f_, (_, shapes, *_) in zip(fs, todo)]

    def restore(s, e, shapes, plans, now, first, us, shape):
        """now: {block: variant} that compiles, first: {block: variant before the exchange}, us: {block: {variant: time}}, shape: the one that did not compile.  -> now with as many of `first`
        as fit, tried in the order of the time they save"""
        order = sorted((q for q in first if us[q][now[q]] > us[q][first[q]]), key=lambda q: (us[q][first[q]] - us[q][now[q]], q))
        for _ in shapes:
            new, ok = dict(now), lambda qs, new: dict(new, **{q: first[q] for q in qs})
            for k in range(0, len(order), 4):                                  # all combinations of four at once, on one shape
                part = order[k:k + 4]
                sets = [c for n in range(1, len(part) + 1) for c in itertools.combinations(part, n)]
                with ProcessPoolExecutor(s.jobs, initializer=B.hextile) as x:
                    fs = [x.submit(whole, (e, s.arch, shape, plans[KN.tag(shape)], ok(c, new), str(s.work / f"whole-{e.stem}-r{i}"), e in s.loose)) for i, c in enumerate(sets)]
                    fit = {c for c, f in zip(sets, fs) if not f.result()}
                got = ()
                for q in part:
                    got = (*got, q) if (*got, q) in fit else got
                new = ok(got, new)
            bad = s.refused([(e, shapes, plans, new)])[0]
            if not bad:
                return new
            shape = bad[2]
        return now

    def swap(s, blocks, need, now, us, stack, x):
        """names with less than `need` bytes; now: {block: variant}, us: {block: {variant: time}}, stack(block, variant)"""
        now, size = dict(now), lambda v: sum(n * stack(q, v[q]) for q, n in blocks.items())
        while size(now) > need:
            best = min(((us[q][v] - us[q][now[q]]) / (n * (stack(q, now[q]) - stack(q, v))), x[q]["forms"][v]["memory"], q, v) for q, n in blocks.items() for v in us[q] if stack(q, v) < stack(q, now[q]))  # noqa: E501
            now[best[2]] = best[3]
        return now, size(now)


class Clock:
    def __init__(s, file): s.file, s.t, s.steps = file, time.time(), {}
    def __call__(s, step):
        s.steps[step], s.t = round(time.time() - s.t, 1), time.time()
        s.file.write_text(json.dumps(s.steps) + "\n")
        print(f"-- {step}: {s.steps[step]:.0f} s", flush=True)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("examples", nargs="+")
    a.add_argument("--arch", required=True)
    a.add_argument("--phone")
    a.add_argument("--shape", nargs="*")
    a.add_argument("--work", default=os.environ.get("TW_PICK_WORK", str(Path.home() / ".cache/tw-pick")))
    a.add_argument("--jobs", type=int, default=16)
    a.add_argument("--keep", type=int, default=20)
    a.add_argument("--sample", type=int, default=0)
    a.add_argument("--all", action="store_true")
    a.add_argument("--tie", type=float, default=.02)
    a.add_argument("--limit", type=int, default=120, help="seconds a program may take to compile")
    a.add_argument("--rows", help="write what was measured, one line per variant and call, to this file (default: rows-<architecture>.jsonl in --work)")
    a.add_argument("--until", choices=["plan", "build", "phone", "choose"], default="choose")
    o = a.parse_args()
    import cases
    work, arch, steps = Path(o.work), o.arch, ["plan", "build", "phone", "choose"]
    work.mkdir(parents=True, exist_ok=True)
    until = lambda s: steps.index(o.until) >= steps.index(s)
    w, tick, todo = None if o.all else weights(arch), Clock(work / f"times-{arch}.json"), []
    # -- plan, screen
    for e in o.examples:
        e = Path(e) if Path(e).exists() else ROOT / "examples" / f"{e}.py"
        shapes = KN.shapes_of(e) + [dict((k, int(v)) for k, v in (y.split("=") for y in s.split(","))) for s in o.shape or ()]
        name = sha(choice.rules_print(), e.read_text(), KN.F.schedule_of(e).read_text(), shapes, *[(HERE / f).read_text() for f in ("calls.py", "whole.py", "bench.py", "ops.py")])
        todo.append([e, shapes, work / f"plan-{e.stem}-{arch}-{name}.pkl"])
    new = [t for t in todo if not t[2].exists()]
    for t, x in zip(new, survey([t[:2] for t in new], arch, o.jobs) if new else ()):
        keep(t[2], lambda: x)
    for t in todo:
        e, shapes, f = t
        (x, plans), use, sampled = pickle.loads(f.read_bytes()), {}, {}
        for q, b in x.items():
            use[q], sampled[q] = screened(b, w, o.keep, o.sample, f"{e.stem} {q}")
        t[2:] = [x, {q: use[q] + sampled[q] for q in x}, points(e, arch, x, {q: use[q] + sampled[q] for q in x}, cases.TF.NMSE[e.stem]), plans]
        print(f"{e.stem} {arch}: {len(shapes)} shapes, {len(x)} blocks, {sum(len(b['forms']) for b in x.values())} variants, {sum(map(len, use.values()))} kept + {sum(map(len, sampled.values()))} sampled", flush=True)
    ps = [(p, x[p["block"]]["calls"][p["call"]]) for _, _, x, _, pts, _ in todo for p in pts]
    print(f"{len(ps)} programs, {len({p['id'] for p, _ in ps})} different")
    tick("plan")
    if not until("build"):
        return
    # -- build
    no = built([p for p, _ in ps], arch, work, o.jobs, o.limit)
    ps = [(p, c) for p, c in ps if p["key"] not in no]
    tick("build")
    out = work / f"phone-{arch}-{sha(sorted({p['id'] for p, _ in ps}))}"
    if not (out / "pkg.sha256").exists():
        package(ps, arch, work, out, o.jobs)
    print(f"package {out}")
    tick("package")
    if not until("phone"):
        return
    # -- phone
    if o.phone:
        run(out, o.phone)
    tick("phone")
    if not until("choose"):
        return
    # -- choose
    res, checks, open_, gone = measured(out, {p["id"]: p["limit"] for p, _ in ps}), Checks(work, o.jobs), [], []
    for e, shapes, x, use, pts, _ in todo:
        for q in x:
            us, lost = {}, {}
            for n in use[q]:
                mine = sorted((p for p in pts if (p["block"], p["variant"]) == (q, n)), key=lambda p: p["call"])
                rs = [res.get(p["id"], []) for p in mine]
                bad = [b for r in rs for y in r for b in y["wrong"]]
                good = [[y["us"] for y in r if y["us"] and not y["noisy"]] for r in rs]
                if why := [no[p["key"]] for p in mine if p["key"] in no]:
                    lost[n] = "not built: " + why[0]
                elif bad:
                    lost[n] = "wrong on the phone: " + bad[0]
                elif not all(good):
                    lost[n] = "no valid time"
                else:
                    us[n] = [float(np.median(g)) for g in good]
            open_.append((e, shapes, x[q], q, us, lost, {n: [p for p in pts if (p["block"], p["variant"]) == (q, n)] for n in us}))
    def settle(ts):
        """{(example, block): (entry, variant, times)}: the choice, right on this machine too"""
        done = {}
        while ts:
            for t in [t for t in ts if not t[4]]:
                ts.remove(t)
                gone.append(f"{t[0].stem} {t[3]}: all {len(t[5])} variants fail, e.g. " + "; ".join(f"{n}: {m[:1500]}" for n, m in list(t[5].items())[:2]))
            now = [(t, *choose(t[2], t[3], t[4], o.tie)) for t in ts]
            checks.run([(p, t[2]["calls"][p["call"]]) for t, v, _ in now for p in t[6][v]])
            ts = []
            for t, v, g in now:
                wrong = [b for p in t[6][v] for b in checks.done[p["id"]]["wrong"]]
                if wrong:
                    t[4].pop(v)
                    t[5][v] = "wrong on this machine: " + wrong[0]
                    ts.append(t)
                else:
                    done[t[0], t[3]] = t, v, g
        if gone:
            raise SystemExit("\n".join(gone))
        return done
    done = settle(list(open_))
    tick("choose")
    # -- together
    tog, cap, where, before, extra, left = Together(arch, work, o.jobs), {}, {}, {}, {}, [t[0] for t in todo]
    stack = lambda e, q, v: max(int((work / "c" / f"{p['pid']}.stack").read_text()) for p in done[e, q][0][6][v])
    by = {t[0]: t for t in todo}
    kept = work / f"together-{arch}-{sha(choice.rules_print(), inspect.getsource(Together), [(e.stem, q, v, sorted(g.items())) for (e, q), (_, v, g) in sorted(done.items(), key=lambda x: (x[0][0].stem, x[0][1]))])}.json"
    if kept.exists():                                                          # the same choice as in an earlier run: nothing to try
        for s, q, v in json.loads(kept.read_text()):
            e = next(x for x in by if x.stem == s)
            tog.changed[e, q] = done[e, q][1]
            done[e, q] = done[e, q][0], v, done[e, q][2]
        left = []
    for turn in range(16):
        if not left:
            break
        names = {e: {q: done[e, q][1] for q in by[e][2]} for e in left}
        said = tog.refused([(e, by[e][1], by[e][5], names[e]) for e in left])
        bad = {e: r for e, r in zip(left, said) if r}
        for e, (blocks, message, where[e]) in bad.items():
            table = {q: done[e, q][2] for q in blocks}
            size = sum(n * stack(e, q, names[e][q]) for q, n in blocks.items())
            cap[e] = .95 * min(size, cap.get(e, size))
            if message.startswith(INSIDE):
                before.setdefault(e, dict(names[e]))
            while True:
                try:
                    new, size = tog.swap(blocks, cap[e], names[e], table, lambda q, v: stack(e, q, v), by[e][2])
                except ValueError:                                             # nothing smaller is left
                    if e not in before:
                        raise SystemExit(f"{e.stem}: no choice of variants fits into one function: {message}")
                    tog.loose.add(e)                                           # it does become C; no choice makes it better
                    new, ts = before[e], []
                    for q, v in new.items():
                        done[e, q] = done[e, q][0], v, done[e, q][2]
                    print(f"{e.stem}: {message}, with every choice of variants", flush=True)
                    break
                ts = [done[e, q][0] for q in blocks if new[q] != names[e][q]]
                checks.run([(p, t[2]["calls"][p["call"]]) for t in ts for p in t[6][new[t[3]]]])
                wrong = [t for t in ts if any(checks.done[p["id"]]["wrong"] for p in t[6][new[t[3]]])]
                if not wrong:
                    break
                for t in wrong:
                    t[5][new[t[3]]] = "wrong on this machine"
                    table[t[3]] = {v: u for v, u in table[t[3]].items() if v != new[t[3]]}
            for t in ts:
                print(f"{e.stem} {t[3]}: {names[e][t[3]]} -> {new[t[3]]} ({table[t[3]][names[e][t[3]]]:.3f} -> {table[t[3]][new[t[3]]]:.3f} us): {message[:200]}", flush=True)
                tog.changed.setdefault((e, t[3]), names[e][t[3]])
                done[e, t[3]] = t, new[t[3]], done[e, t[3]][2]
        left = list(bad)
        if not left:
            break
    else:
        raise SystemExit(f"no choice of variants fits into one function: {[e.stem for e in left]}")
    for e in where:
        first = {q: v for (a, q), v in tog.changed.items() if a == e}
        now = {q: done[e, q][1] for q in by[e][2]}
        new = tog.restore(e, by[e][1], by[e][5], now, first, {q: done[e, q][2] for q in first}, where[e])
        for q, v in first.items():
            t, _, g = done[e, q]
            done[e, q] = t, new[q], g
            print(f"{e.stem} {q}: {v} -> {new[q]} ({g[v]:.3f} -> {g[new[q]]:.3f} us)" + (" back" if new[q] == v else ""), flush=True)
            if new[q] == v:
                del tog.changed[e, q]
    kept.write_text(json.dumps([(e.stem, q, done[e, q][1]) for e, q in tog.changed]) + "\n")
    tick("together")
    # -- final
    def right_here(e, names):
        """the blocks of an example whose variant in `names` is wrong on this machine"""
        ts = {q: done[e, q][0] for q in names}
        checks.run([(p, t[2]["calls"][p["call"]]) for q, t in ts.items() for p in t[6][names[q]]])
        return [q for q, t in ts.items() if any(checks.done[p["id"]]["wrong"] for p in t[6][names[q]])]
    cand = {}
    for e in by:
        now, us = {q: done[e, q][1] for q in by[e][2]}, {q: dict(done[e, q][2]) for q in by[e][2]}
        while True:
            cand[e] = final.candidates(now, us, lambda q, v: stack(e, q, v), choice.build(e, arch)["options"])
            wrong = [(q, c[q]) for c, _ in cand[e] if c != now for q in right_here(e, c) if c[q] != now[q]]
            if not wrong:
                break
            for q, v in wrong:
                us[q].pop(v, None)
    got = final.weigh(cand, by, arch, work, o, run, measured)
    open_ = lambda e: final.best(cand[e], [g[0] for g in got[e]], o.tie) is None
    tired = {e: [k for k, g in enumerate(got[e]) if g[1] == final.UNTIMED] for e in cand if open_(e)}
    tired = {e: ks for e, ks in tired.items() if ks}
    if tired:                                                                  # right, but the phone lowered its clocks: once more with long pauses
        print(f"no valid time: {[e.stem for e in tired]}; once more with pauses", flush=True)
        slow = work / "rested"
        slow.mkdir(exist_ok=True)
        (slow / f"o-{arch}").is_symlink() or (slow / f"o-{arch}").symlink_to((work / f"o-{arch}").resolve())
        for e, g in final.weigh({e: [cand[e][k] for k in ks] for e, ks in tired.items()}, by, arch, slow, o, run, measured, "--rest 3000 --samples 3").items():
            for k, x in zip(tired[e], g):
                got[e][k] = x
    none = {e: cs for e, cs in cand.items() if not any(g[0] or g[1] == final.UNTIMED for g in got[e])}
    if none:                                                                   # the variants of all candidates share a fault that only the whole kernel shows
        for e in none:
            print(f"{e.stem} whole kernel: no candidate is right ({got[e][0][1]}); one block at a time with its next variant", flush=True)
            now, us = cand[e][0][0], {q: dict(done[e, q][2]) for q in by[e][2]}
            while wrong := [(q, c[q]) for c, _ in final.exchanged(now, us, ()) for q in right_here(e, c) if c[q] != now[q]]:
                for q, v in wrong:
                    us[q].pop(v, None)
            none[e] = final.exchanged(now, us, choice.build(e, arch)["options"])
        for e, g in final.weigh(none, by, arch, work, o, run, measured).items():
            cand[e], got[e] = cand[e] + none[e], got[e] + g
    untimed = set()
    for e, cs in cand.items():
        while True:
            i = final.best(cs, [g[0] for g in got[e]], o.tie)
            if i is None and (i := next((k for k, g in enumerate(got[e]) if g[1] == final.UNTIMED), None)) is not None:
                untimed.add(e)
                print(f"{e.stem}: the whole kernel is right but has no time at the full clocks; the choice of the block times stays", flush=True)
            if i is None:
                raise SystemExit(f"{e.stem}: no choice of variants is right in the whole kernel: " + "; ".join(str(g[1])[:300] for g in got[e]))
            names, options = cs[i]
            lean = [q for q in names if names[q] != done[e, q][1]]                # exchanged, for whatever reason
            r = tog.refused([(e, by[e][1], by[e][5], names)])[0] if lean else None
            if not r:
                break
            got[e][i] = None, f"does not fit together: {r[1]}"
        for q in lean:
            tog.changed.setdefault((e, q), done[e, q][1])
            done[e, q] = done[e, q][0], names[q], done[e, q][2]
        extra[e] = [x for x in options if x not in choice.build(e, arch)["options"]]
        print(f"{e.stem} whole kernel: " + ", ".join(f"{'*' if k == i else ''}{'fastest' if c == cs[0][0] else ' '.join(f'{q}={v}' for q, v in c.items() if v != cs[0][0][q])}{' ' + ' '.join(op) if op else ''}: {f'{g[0]:.1f} us' if g[0] else g[1][:120]}" for k, ((c, op), g) in enumerate(zip(cs, got[e]))), flush=True)  # noqa: E501
    tick("final")
    for (e, shapes, x, q, us, lost, _), v, g in done.values():
        why = {}
        for m in lost.values():
            why[m.split(":")[0]] = why.get(m.split(":")[0], 0) + 1
        record(e, arch, shapes, x, v, g, dict(example=e.stem, block=q, out=why, **({"alone": tog.changed[e, q]} if (e, q) in tog.changed else {}), **({"package": extra[e]} if extra[e] else {}), **({"whole": "right, not timed"} if e in untimed else {}), date=time.strftime("%Y-%m-%d")))
        print(f"{e.stem} {q}: {v} {g[v]:.3f} us, fastest {min(g, key=g.get)} {min(g.values()):.3f}, {len(g)} measured, out {why or 0}", flush=True)
    print(f"{checks.ran} programs run by gcc; all steps {sum(tick.steps.values()):.0f} s")
    import phone
    import rows
    rows.write([(e, x, pts) for e, _, x, _, pts, _ in todo], arch, work, res, checks.done, no, Path(o.rows) if o.rows else work / f"rows-{arch}.jsonl", o.jobs, phone.Kit(arch).bin)


if __name__ == "__main__":
    main()
