"""Code of the vector blocks of an outer program, derived from the @block equations of its example file (tw_derive -> tw_gen).
No code is stored: the equations are translated, the variants are derived and the one that was fastest on the phone (choice.py: picks/<architecture>.json) is rendered.

In steps/schedules/<case>.py:  BUILD = {architecture: (-mllvm options that the package is compiled with, ..)}      OFF = {architecture: (HexTile rules that are switched off for it, ..)}
                               STREAM_DEPTH = {block of the serial program: groups on the way per thread}
Which @block a block of the serial program runs, and in which of the forms below, follows from the example (records.py):
  stream   the transfer before the block is part of it (FUSE of the same file, common.py fuse): every thread fetches its own rows
  span     the block gives a flag per column and the range of the flagged columns is wanted
  parts    the block gives one number per row for its columns, and the next block merges such numbers: every worker takes a share of the columns
The loops of these three forms are texts written by hand (STREAM, SPAN, PARTS); they hold no operator and the conditions for them are checked.

usage: python derived.py <examples/case.py> <out dir> [v79 | v81]      writes <out dir>/<block>.py"""
import ast
import hashlib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import choice  # noqa: E402
import common as C  # noqa: E402


def literal(example, name, default):
    """a literal of steps/schedules/<case>.py"""
    f = C._serial_front().schedule_of(example)
    n = next((n.value for n in ast.parse(f.read_text() if f.exists() else "").body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == name), None)
    if n is None:
        return default
    plain = lambda x: ast.literal_eval(x) if not isinstance(x, (ast.Call, ast.Dict)) else dict([(k.arg, plain(k.value)) for k in x.keywords]) if isinstance(x, ast.Call) \
        else {ast.literal_eval(k): plain(v) for k, v in zip(x.keys, x.values)}
    return plain(n)


variant = choice.variant                                       # (example, block, arch) -> name


def find(problem, variant):
    """the descriptor of a variant of a problem dict"""
    v = choice.every(problem).get(variant)
    if v is None:
        raise SystemExit(f"no variant {variant} is derived for these equations")
    return v


def render(problem, variant):
    """the source of one variant of a problem dict"""
    v = find(problem, variant)
    import gen
    return gen.render(gen.Eqs(problem), v)


def options(problem, variant, arch, build, who):
    """refuse a variant that is only known to compile right with options that the package is not built with (build: BUILD of the schedule file)"""
    lack = choice.lacks(find(problem, variant), arch, build)
    if lack:
        raise SystemExit(f"{who}: variant {variant} on {arch} is only right when the package is compiled with {' '.join(lack)}; say so in BUILD of the schedule file or take another variant")


def one_group(p, n):
    """the problem of a block for exactly n rows, n constant.  The rows beyond the length are not specified (pad None / any), so the last group is computed whole."""
    count, full, _ = p["axes"]["i"]
    assert count in p["runtime"] and full is None, "the number of rows is a run-time length"
    sig = re.sub(rf", {count}(?=[,)])", "", p["signature"], count=1)
    return dict(p, axes=dict(p["axes"], i=(str(n), None, n)), runtime=tuple(x for x in p["runtime"] if x != count), signature=sig)


STREAM = '''

@H.worker
def {fn}_stream(tid, nworkers, {src}, ring, {dst}, first_row, {rows}, {rest}):
    H.stack_budget(65536)
    rows = H.scalar_cast({rows}, "int32")
    tickets = H.alloc_ticket_array({D}, engine="dma")
    groups = H.ceildiv(rows, {R})
    share = H.ceildiv(groups, nworkers)
    lo = H.min(tid * share, groups)
    hi = H.min(lo + share, groups)
    for g in H.serial(lo, H.min(lo + {D}, hi)):
        n = H.min({R}, rows - g * {R})
        tickets[g - lo] = H.dma_submit(
            dst=ring[tid, g - lo, 0:n, 0:{width}],
            src={src}[first_row + g * {R}:first_row + g * {R} + n, 0:{width}],
        )
    for g in H.serial(lo, hi):
        b = (g - lo) % {D}
        H.wait_dma(tickets[b])
        {call}
        if g + {D} < hi:
            m = H.min({R}, rows - (g + {D}) * {R})
            tickets[b] = H.dma_submit(
                dst=ring[tid, b, 0:m, 0:{width}],
                src={src}[first_row + (g + {D}) * {R}:first_row + (g + {D}) * {R} + m, 0:{width}],
            )
'''


def stream(p, variant, depth):
    """A block that reads rows of DDR through a small ring per thread: the transfer of the rows and the block are one loop over groups of R rows
    (R = the rows of one step of the variant); a thread waits for a group, computes it and fetches the group `depth` further on into the place it has just freed.
    Allowed when row i of the output depends on row i of the input only, the block has one input and one output, and the rows beyond the length are not specified.
    A tile output gets whole groups (what is stored behind the last row is not specified); a row output gets the rows that are there and nothing behind them.
    The loop itself is a text written by hand (STREAM); the size of a group, the arguments and the block inside it come from the variant and the equations."""
    ins = [n for n, t in p["tensors"].items() if n not in outputs(p)]
    outs = outputs(p)
    bad = [m for ok, m in ((len(ins) == 1 and len(outs) == 1, "one input and one output"), (not p["state"] and not p["temp"], "no state and no scratch"),
                           (all(tuple(t.index) == ("i",) and t.view is None and t.init is None for t in p["tensors"].values()), "every tensor is read at its own row"),
                           (not re.search(r"\bi\b|(sum|max|cumsum)_i\b", p["eqs"]), "no step along the rows"),
                           (all(t.absent is None for t in p["tensors"].values()), "no optional tensor"),
                           (p["axes"]["j"][0] == p["axes"]["j"][1], "one width"),
                           (p["tensors"][outs[0]].pad_i in (None, "any"), "the rows beyond the length are not specified") if outs else (False, "an output"),
                           (outs and p["tensors"][outs[0]].fmt in ("row", "tile"), "the output is stored by rows or tiles"),
                           (p["tensors"][ins[0]].fmt == "row" if ins else False, "the input is stored by rows")) if not ok]
    if bad:
        raise SystemExit(f"this block cannot be streamed, it needs: {'; '.join(bad)}")
    R = int(re.match(r"[a-z]*[A-Z]+b(\d+)", variant)[1])
    rows, sig = p["axes"]["i"][0], re.search(r"def (\w+)\((.*)\):", p["signature"])
    src, dst = p["tensors"][ins[0]].param, p["tensors"][outs[0]].param
    rest = [x for x in re.split(r",\s*", sig[2]) if x not in ("tid", "nworkers", src, dst, rows)]
    whole = p["tensors"][outs[0]].fmt == "tile"
    body = render(one_group(p, R) if whole else p, variant)
    put = {src: "ring[tid, b, :, :]", dst: f"{dst}[g * {R}:g * {R} + {R}, :]", rows: f"H.min({R}, {rows} - g * {R})", "tid": "0", "nworkers": "1"}
    call = f"{sig[1]}_w1({', '.join(put.get(x, x) for x in re.split(', *', sig[2]) if not (whole and x == rows))})"
    return body.rstrip() + "\n" + STREAM.format(fn=sig[1], src=src, dst=dst, rows=rows, rest=", ".join(rest), call=call, width=p["axes"]["j"][0], D=depth, R=R)


SPAN = '''

@H.inline
def {fn}_any({args}, group, flags, {width}):
    {call}
    seen = H.load_vector(flags[0:64])
    if (group + 1) * 64 > {width}:
        seen = H.keep(seen, {width} - group * 64, fill=0)
    return H.extract(H.cast(H.lane_max_x4(seen, seen, seen, seen), "float32"), 0)


@H.inline
def {fn}_span({args}, flags, span, {width}):
    lo = H.scalar("int32", 0)
    hi = H.scalar("int32", H.ceildiv({width}, 64) - 1)
    found = H.scalar("int32", 0)
    while found == 0 and lo <= hi:
        if {fn}_any({args}, lo, flags, {width}) > 0.5:
            found = 1
        else:
            lo = lo + 1
    if found == 0:
        span[0] = H.scalar_cast(0, "int32")
        span[1] = H.scalar_cast(0, "int32")
    else:
        found = 0
        while found == 0 and hi > lo:
            if {fn}_any({args}, hi, flags, {width}) > 0.5:
                found = 1
            else:
                hi = hi - 1
        span[0] = H.scalar_cast(lo * 64, "int32")
        span[1] = H.scalar_cast(H.min(hi * 64 + 64, {width}), "int32")
'''


def span(p, variant, width):
    """The range (serial_front.column_range) of a block u = where(condition per column, 1, 0): [start, end) of the columns where u is not 0, rounded out to 64 columns, (0, 0) when there is
    none.  The block is written for 64 columns; its columns do not depend on each other, so the 64-column groups can be computed in any order and only as many as
    the answer needs: from the left up to the first group with a 1, then from the right.  Columns from `width` on do not count (they may hold anything).
    The two loops are a text written by hand (SPAN); what is computed for a group is the derived block.  Buffers are stored in whole groups of 64 columns."""
    ins, outs = [n for n in p["tensors"] if n not in outputs(p)], outputs(p)
    T = p["tensors"]
    flag = outs and re.search(rf"(^|\n)\s*{outs[0]}\s*=\s*where\([^\n]*, 1, 0\)\s*($|\n)", p["eqs"])
    bad = [m for ok, m in ((len(outs) == 1 and T[outs[0]].fmt == "row" and T[outs[0]].index == () and T[outs[0]].dtype == "float16", "one output, a float16 row that is the same for every i"),
                           (flag, "the output is where(condition, 1, 0)"), (not p["state"] and not p["temp"], "no state and no scratch"),
                           (tuple(p["axes"]["j"][:2]) == ("64", "64"), "the equations are written for 64 columns"),
                           (not re.search(r"\bj\b|_j\b|\btril\b|\binverse\b|@", p["eqs"]), "columns that do not depend on each other or on their number"),
                           (all(t.fmt in ("row", "vec") and t.view is None and t.absent is None for t in T.values()), "inputs stored by rows")) if not ok]
    if bad:
        raise SystemExit(f"no column range of this block, it needs: {'; '.join(bad)}")
    sig = re.search(r"def (\w+)\((.*)\):", p["signature"])
    names, out = [x for x in re.split(", *", sig[2])], T[outs[0]].param
    cut = {out: "flags[0:64]", "tid": "0", "nworkers": "1"}
    for n in ins:                                              # the group of a tensor with columns; a per-row value is the same for every group
        if T[n].fmt == "row":
            cut[T[n].param] = f"{T[n].param}[{':, ' * len(T[n].index)}group * 64:group * 64 + 64]"
    args = ", ".join(x for x in names if x not in ("tid", "nworkers", out))
    return render(p, variant).rstrip() + "\n" + SPAN.format(fn=sig[1], args=args, call=f"{sig[1]}_w1({', '.join(cut.get(x, x) for x in names)})", width=width)


def outputs(p):
    return [n for n in p["tensors"] if re.search(rf"(^|[\n;])\s*{n}\s*=", p["eqs"])]


def problems_of(example):
    sys.path.insert(0, str(ROOT / "tw_gen"))
    import problems
    return {k: problems.lang.translate(b) for k, b in problems.blocks_of(Path(example).resolve()).items()}


def grain(example, shape):
    """[message]: sizes of the shape that a block takes as they are, without padding, and that are not a multiple of its grain.  The code of such a block
    touches whole groups of columns (rows), so another size gives wrong results."""
    bad = set()
    for n, p in problems_of(example).items():
        for axis, (length, full, m) in p["axes"].items():
            if length in shape and full in (None, length) and shape[length] % m:
                bad.add(f"{length} = {shape[length]} is not a multiple of {m}, which block {n} needs ({'columns' if axis == 'j' else 'rows'})")
    return sorted(bad)


PARTS = '''

@H.worker
def {fn}_parts(tid, nworkers, {args}):
    H.stack_budget(65536)
    groups = H.ceildiv({valid}, {m})
    lo = groups * tid // nworkers * {m}
    hi = groups * (tid + 1) // nworkers * {m}
    {call}
'''


def parts(p, variant, made):
    """A block whose results `made` are one number per row over the columns (max_j / sum_j): worker t of n computes them for the t-th share of the columns
    (whole groups; every share has one, as there are no more workers than groups) into row t of the buffer, the other results at their own columns.
    records.py checks that the reader merges the rows with the same max / sum."""
    T, (valid, full, m) = p["tensors"], p["axes"]["j"]
    results = outputs(p)
    bad = [x for ok, x in ((not p["state"] and not p["temp"], "no state and no scratch"), (full not in (None, valid), "a length with a room of its own"),
                           (all(n in made for n in results if T[n].fmt == "vec"), "every result that is one number per row is merged by the next block"),
                           (not re.search(r"\bj\b|cumsum_j|\btril\b|\binverse\b|@", p["eqs"]), "columns that do not depend on their number"),
                           (all(t.view is None and t.fmt in ("row", "tile", "vec") for t in T.values()), "values stored by rows or tiles")) if not ok]
    if bad:
        raise SystemExit(f"this block cannot run in parts, it needs: {'; '.join(bad)}")
    sig = re.search(r"def (\w+)\((.*)\):", p["signature"])
    names = [x for x in re.split(", *", sig[2]) if x not in ("tid", "nworkers")]
    put = {valid: f"H.min({valid}, hi) - lo", full: "hi - lo"}
    for n, t in T.items():
        if t.fmt in ("row", "tile"):
            put[t.param] = f"{t.param}[{':, ' * len(t.index)}lo:hi]"
        elif n in made:
            put[t.param] = f"{t.param}[tid, :]"
    return render(p, variant).rstrip() + "\n" + PARTS.format(fn=sig[1], args=", ".join(names), valid=valid, m=m, call=f"{sig[1]}_w1(0, 1, {', '.join(put.get(x, x) for x in names)})")


def writers(example, arch="v81"):
    """{block of the serial program: (@block, problem, function variant -> source)} for every vector block, in the form its place asks for"""
    import records
    R, out = records.Records(example, arch), {}
    R.all()
    for b, x in R.sk.blocks.items():
        if not {d[0] for _, d, _ in R.body(b)} & {"vector", "main"}:
            continue
        q, args, rng = R.equations(b)
        p = R.P[q]
        if len(R.body(b)) == 2 and R.body(b)[0][1][0] == "transfer":
            w = lambda v, p=p, d=R.depth[b]: stream(p, v, d)
        elif len(R.body(b)) == 1 and rng:
            w = lambda v, p=p, n=R.vals[args[0].id]["dims"][-1][0]: span(p, v, n)
        elif len(R.body(b)) == 1 and b in R.partition():
            w = lambda v, p=p, made=[o for o, w in zip(R.results(p), x.writes) if w in R.parted()]: parts(p, v, made)
        else:
            w = lambda v, p=p: render(p, v)
        out[b] = q, p, w
    return out


def code(example, arch="v81"):
    """{block: dict(source, equations, variant, sha256)} for every vector block of the serial program"""
    out = {}
    for b, (q, p, write) in writers(example, arch).items():
        v = variant(example, q, arch)
        options(p, v, arch, choice.build(example, arch)["options"], f"{example} {q}")
        t = write(v)
        out[b] = dict(source=t, equations=q, variant=v, sha256=hashlib.sha256(t.encode()).hexdigest())
    return out


if __name__ == "__main__":
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for b, x in code(sys.argv[1], *sys.argv[3:4]).items():
        (out / f"{b}.py").write_text(x["source"])
        print(b, x["equations"], x["variant"], x["sha256"][:16])
