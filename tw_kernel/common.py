"""Shared by check / to_solver / compare: read the serial skeleton, the basic operations, formulas of the block records."""
import ast
import importlib.util
import inspect
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).parent
PROJECT = Path(__file__).resolve().parents[2]
THREADS, TILE, TILE_BYTES, CAPACITY = 6, 32, 2048, 8 << 20
ENGINES = {"main": 0, "vector": 0, "matrix": 1, "transfer": 2}          # queue of the solver; vector blocks run while the main thread waits
# op of hardware.md -> (engine, coefficient of calib-H.json)
OPS = {"dma_kib": ("transfer", "transfer:dma_kib"), "tile_mul": ("matrix", "matrix:hmx_tile"), "tile_out": ("matrix", "matrix:hmx_out"),
       "diag_tile": ("matrix", "matrix:prefix"), "diag_tile_only": ("matrix", "matrix:norm"),
       "pack_pair_rowmajor": ("vector", "vector:prepare_q_pair"), "pack_pair_colmajor": ("vector", "vector:prepare_v"),
       "pack_tile_transposed": ("vector", "vector:prepare_k_tile"), "pack_strip_transposed": ("vector", "vector:prepare_k_col"),
       "softmax_group": ("vector", "vector:softmax_row"), "softmax_cell": ("vector", "vector:softmax_v4"),
       "unpack_row": ("vector", "vector:store_vtcm"), "unpack_row_ddr": ("vector", "vector:store_ddr"),
       "fetch_pack_kib": ("vector", "vector:pack_two_buffers"), "fetch_pack_kib_1buf": ("vector", "vector:pack_one_buffer"),
       "unpack_kib": ("vector", "vector:unpack_kib_onchip"), "unpack_kib_ddr": ("vector", "vector:unpack_kib_to_ddr"),
       "invert_row": ("main", "coordinator:inverse_row_known")}         # plus a term of the code generator, see to_solver.op_us
# operations priced alone on the phone: numbers in calib/blocks.json
HARDWARE, MEASURED = "hexagon-v81", {}
ONE_BLOCK = {}                                   # operation -> its price / the normal price, if the outer loop has one block only and the compiler knows its length


def learn(op, contention, price):
    """An operation with a price of its own.  contention: kind of vector work, the name picks it in predict.py; "main": a block of the main thread."""
    OPS[op] = ("main", f"coordinator:{op}") if contention == "main" else ("vector", f"vector:{contention}_{op}")
    MEASURED[OPS[op][1]] = price


def recorded(path):
    """Prices written down by an earlier pipeline run (its library.json) instead of those in calib/: the same plans can be made again later."""
    for x in json.loads(Path(path).read_text()).values():
        for o, price in x["price"].items():
            if o not in OPS:
                raise SystemExit(f"{o}: no entry in calib/blocks.json, so its kind of work is not known")
            MEASURED[OPS[o][1]] = price


for _o, _x in json.loads((HERE.parent / "calib/blocks.json").read_text()).items():
    if _o != "_":
        learn(_o, _x["contention"], _x["price"])
        if "one_block" in _x:
            ONE_BLOCK[_o] = _x["one_block"] / _x["price"]
START = {"fetch_pack_kib": ("pack:fill2", "coordinator:pass"), "fetch_pack_kib_1buf": ("pack:fill1", "coordinator:pass")}      # once per run of the block
ceildiv = lambda a, b: -(-a // b)
align_up = lambda a, m: ceildiv(a, m) * m
ENV = {"__builtins__": {}, "ceildiv": ceildiv, "align_up": align_up, "min": min, "max": max}
FUNCS = set(ENV) - {"__builtins__"}
TILED = {"tile_rows": ("row", False), "tile_rows_t": ("row", True), "tile_cols": ("column", False)}       # layout -> order of the tiles, transposed inside a tile
LAYOUTS, TYPES = {"rows", "diag", *TILED}, {"float16": 2, "float32": 4, "int32": 4}
ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Call, ast.Name, ast.Load, ast.Constant, ast.Add, ast.Sub,
           ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.USub, ast.And, ast.Or, ast.Not, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)


def formula(text, names):
    """Compiled formula; ValueError says what is wrong with it."""
    try:
        tree = ast.parse(str(text), mode="eval")
    except SyntaxError:
        raise ValueError(f"不是合法的公式：{text!r}")
    called = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    for n in ast.walk(tree):
        if not isinstance(n, ALLOWED) or isinstance(n, ast.Constant) and not isinstance(n.value, (int, float)):
            raise ValueError(f"{text!r} 里有不允许的写法：{ast.unparse(n) or type(n).__name__}")
        if isinstance(n, ast.Call) and not (isinstance(n.func, ast.Name) and n.func.id in FUNCS and not n.keywords):
            raise ValueError(f"{text!r} 里只能调用 {sorted(FUNCS)}")
        if isinstance(n, ast.Name) and n.id not in (FUNCS if id(n) in called else names):
            raise ValueError(f"{text!r} 里的 {n.id!r} 不能用；这里可用的名字：{sorted(names)}")
    return compile(tree, "<formula>", "eval")


def part(text):
    """Operand of a product: "name" or "name[r0:r1, c0:c1]" (whole tiles, constants, the last two axes) -> (name, ((r0, r1), (c0, c1)) or None)."""
    m = re.fullmatch(r"\s*(\w+)\s*(?:\[\s*(\d+)\s*:\s*(\d+)\s*,\s*(\d+)\s*:\s*(\d+)\s*\])?\s*", str(text))
    if not m:
        raise ValueError(f"products：看不懂 {text!r}，应为 名字 或 名字[r0:r1, c0:c1]，区间用整数")
    x = [m[i] and int(m[i]) for i in (2, 3, 4, 5)]
    return m[1], None if x[0] is None else ((x[0], x[1]), (x[2], x[3]))


def lead(shape, loops, tiled):
    """Which loops of a matrix record (each) the leading axes of an operand follow: [index into loops], or None.  A constant loop may be missing: the buffer is the same for all its rounds."""
    out, at = [], 0
    for e in shape:
        while at < len(loops) and str(e).strip() != str(tiled.get(loops[at], loops[at])):
            if loops[at] in tiled:
                return None
            at += 1
        if at == len(loops):
            return None
        out.append(at)
        at += 1
    return out if not any(x in tiled for x in loops[at:]) else None


def products(r):
    """The products of a matrix record, in order: [{"dst", "lhs", "rhs", ...}] (the short form with one product is not listed here)."""
    return r.get("products") or []


# Forms of the outer code that are not the default, separated by blanks.  The plan and the code must be made with the same ones.
#   matrix_thread: the products run in one persistent job of the matrix thread, which goes through the plan by itself; the main thread posts a block with one store and waits for it with one load
OUTER = set(os.environ.get("TW_OUTER", "").split())
assert OUTER <= {"matrix_thread"}, f"TW_OUTER: {OUTER}"


def matrix_thread(sk, info, v):
    """Scale factors of the products if the plan can run in the matrix_thread form, or the reason (text) why it stays in the default form."""
    B, jobs = sk.blocks, [b for b in sk.blocks if info[b]["engine"] == "matrix"]
    if not jobs:
        return "no matrix block"
    if sk.within:
        return "the length of the inner loop is known at run time only"
    buf = {n: pick(x, v) for r in info.values() for n, x in r["buffers"].items()}
    scales = []
    for b in jobs:
        if B[b].place == "outer" or b in sk.notes["AHEAD"] or not products(info[b]):
            return f"{b}: not a block of the pipeline with a list of products"
        for w in B[b].writes:
            if B[b].place != "unit" and all(info[r]["engine"] == "transfer" for r in B if w in B[r].params):
                return f"{b}: {w} is read by copies only"
        for q in products(info[b]):
            x = {k: (part(q[k]), buf[part(q[k])[0]]) for k in ("dst", "lhs", "rhs")}
            size = {k: [z - a for a, z in cut] if cut else [eval(str(e), ENV, v) for e in y["shape"][-2:]] for k, ((_, cut), y) in x.items()}
            lay = {k: y["layout"] for k, (_, y) in x.items()}
            if any(y["type"] != "float16" for _, y in x.values()) or any(n % TILE for s in size.values() for n in s) or size["lhs"][1] > TILE * TILE:
                return f"{b}: sizes or element types of {q}"
            if lay["dst"] not in ("tile_rows", "tile_cols") or lay["lhs"] != "tile_rows" or lay["rhs"] != "tile_cols" and not (lay["rhs"] == "tile_rows" and size["rhs"] == [TILE, TILE]):
                return f"{b}: layouts of {q}"
            if x["dst"][0][0] in (x["lhs"][0][0], x["rhs"][0][0]):
                return f"{b}: a product in place"
            s = float(eval(str(q.get("scale", 1)), {"sqrt": lambda y: y ** 0.5}, v))
            scales += [s] * (s not in scales)
    return scales


@dataclass
class Block:
    name: str
    params: list
    writes: list
    place: str = None          # "unit" in the innermost loop, "pre" / "post" before / after it, "outer": before the pipeline of an outer block starts


@dataclass
class Skeleton:
    shape: list
    derived: dict
    tensors: list
    tiles: list                # [(actual length, total, block size name)], outer then inner
    heads: tuple               # (variable, count) of the loop between them, or (None, "1")
    blocks: dict               # in serial order
    states: set
    notes: dict
    kernel: str
    types: dict                # tensor -> (element type, [extents])
    within: tuple = None       # (buffer, grid): the inner loop runs over [buffer[0], buffer[1]) only, rounded outwards to grid

    def reads(self, b): return [p for p in b.params if p not in self.loopvars()]
    def loopvars(self): return {t[0] for t in self.tiles} | {self.heads[0]}
    def sizes(self): return {*self.shape, *self.derived, *(t[2] for t in self.tiles), "threads"}
    def actual(self, b): return {t[0] for t in self.tiles} & set(b.params) | ({"first", "last"} if b.place == "unit" else set())

    def scope(self, s, t):
        """Values of everything but the actual lengths."""
        v = dict(s, **t, threads=THREADS)
        for k, e in self.derived.items():
            v[k] = eval(e, ENV, v)
        return v

    def ops(self): return {o: x for o, x in OPS.items() if o in self.notes.get("OPS", OPS)}      # OPS in the skeleton: the operations shown to the translation
    def grid(self, name, upto, grid=TILE): return self.notes["SIZES"][name] if name in self.notes.get("SIZES", {}) else range(grid, align_up(upto, 256) + 1, grid)

    # ---- a buffer may have several writers: one that fills it before the loop, then blocks of the loop that update it in place, in serial order ----
    def writers(self, w): return [b for b, x in self.blocks.items() if w in x.writes]
    def initial(self, w): return next((b for b in self.writers(w) if self.blocks[b].place != "unit" and len(self.writers(w)) > 1), None)
    def carried(self): return self.states | {w for x in self.blocks.values() for w in x.writes if w not in self.tensors and self.initial(w)}        # lives from one unit to the next

    def source(self, b, w):
        """Which block wrote the value of w that b reads: [(block, units back)]; a value of the unit before can also come from the block that filled the buffer: (that block, None)."""
        order, ws = list(self.blocks), self.writers(w)
        unit = [x for x in ws if self.blocks[x].place == "unit"]
        if self.blocks[b].place != "unit" or not unit:
            return [(x, 0) for x in ws[-1:]]
        before = [x for x in unit if order.index(x) < order.index(b)]
        return [(before[-1], 0)] if before else [(unit[-1], 1)] + [(x, None) for x in [self.initial(w)] if x]

    def scope(self, s, t):
        """Values of everything but the actual lengths."""
        v = dict(s, **t, threads=THREADS)
        for k, e in self.derived.items():
            v[k] = eval(e, ENV, v)
        return v


def _serial_front():
    """steps/serial_front.py: the definitions of the blocks of an example and the check of a call"""
    if "serial_front" not in sys.modules:
        spec = importlib.util.spec_from_file_location("serial_front", HERE / "steps/serial_front.py")
        sys.modules["serial_front"] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules["serial_front"])
    return sys.modules["serial_front"]


def _literals(path):
    """module-level NAME = literal assignments of a file, in order (read with ast, not run)"""
    tree = ast.parse(Path(path).read_text()) if Path(path).exists() else ast.Module(body=[])
    return {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name) and not isinstance(n.value, ast.Call) and n.targets[0].id not in ("BLOCK_ABI", "BUILD", "OFF", "SWEEP", "STREAM_DEPTH", "WORK")}      # tw_front/lang.py, choice.py, tw_pick, derived.py, records.py


def fuse(sk, pairs, engine):
    """FUSE of steps/schedules/<case>.py: {name of the block that is left: [first block, second block]}, one of the two a transfer, the other a vector block.
      transfer, vector: the block fetches its own input (derived.py stream);   vector, transfer: the block writes its output where the transfer would put it.
    The choice is made by hand; what is checked here: the second follows the first in the same loop and the buffer between them has no other reader or writer."""
    for name, (a, b) in pairs.items():
        order, x, y = list(sk.blocks), sk.blocks[a], sk.blocks[b]
        between = [w for w in x.writes if w in y.params]
        others = [n for n, z in sk.blocks.items() if n not in (a, b) and set(between) & {*z.params, *z.writes}]
        assert {engine[a], engine[b]} == {"transfer", "vector"}, f"FUSE {name}: one transfer and one vector block"
        assert order.index(b) == order.index(a) + 1 and x.place == y.place and list(x.writes) == between and len(between) == 1 and not others and not set(between) & set(sk.states), \
            f"FUSE {name}: {between} must be written by {a} and read by {b} only, right after it in the same loop"
        z = Block(name, list(dict.fromkeys([*x.params, *(p for p in y.params if p not in between)])), y.writes)
        z.place = x.place
        sk.blocks = {name if n == a else n: z if n == a else v for n, v in sk.blocks.items() if n != b}
    return sk


def parse(path):
    """The skeleton of examples/<case>.py: the serial program (@kernel) and its blocks (@block equations or @vector / @matrix / @transfer /
    @main formulas; a block reads the arguments and writes the names of its call).  The notes for the solver come from
    steps/schedules/<case>.py."""
    D = _serial_front()
    path = Path(path)
    tree = ast.parse(path.read_text())
    D.check_formulas(path, tree)
    # module-level literals of the example: SHAPE, DERIVED (calls: axes and facts of the equations, tw_front, are skipped)
    notes = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and not isinstance(n.value, ast.Call)}
    notes.update(_literals(D.schedule_of(path)))
    is_kernel = lambda n: any(isinstance(d, ast.Name) and d.id == "kernel" for d in n.decorator_list)
    kernel, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and is_kernel(n)]
    defs = D.definitions(tree)
    D.loop_kinds(kernel, defs, path)                            # each(n) and steps(length, size) only
    D.check_lengths(kernel, defs, path)
    sk = Skeleton(notes.pop("SHAPE"), notes.pop("DERIVED"), [a.arg for a in kernel.args.args], [], (None, "1"), {}, set(), notes, kernel.name,
                  {a.arg: (m[1], [x.strip() for x in m[2].split(",")]) for a in kernel.args.args for m in [a.annotation and re.match(r"(\w+)\[(.*?)\]", a.annotation.value)] if m})

    def walk(body, depth, loops=()):
        for s in body:
            where = f"line {s.lineno}"
            if isinstance(s, ast.For):
                kind, a = s.iter.func.id, s.iter.args
                if kind == "steps":
                    if s.iter.keywords:
                        x = {k.arg: ast.literal_eval(k.value) for k in s.iter.keywords}
                        assert len(sk.tiles) == 1 and set(x) == {"within", "grid"}, f"{where}: only the inner loop over pieces can have within= and grid="
                        sk.within = x["within"], x["grid"]
                    sk.tiles.append((s.target.id, ast.unparse(a[0]), a[1].value))
                else:
                    sk.heads = (s.target.id, ast.unparse(a[0]))
                walk(s.body, depth + (kind == "steps"), (*loops, s.target.id))
            elif D.start_values(s):                             # states: maxima, sums, acc = -10000, 0, 0
                sk.states |= {x.id for t in s.targets for x in (t.elts if isinstance(t, ast.Tuple) else [t])}
            else:
                name, out = s.value.func.id, s.targets[0]
                out = [x.id for x in out.elts] if isinstance(out, ast.Tuple) else [out.id]
                params = [ast.unparse(D.piece(a, loops)) for a in s.value.args]
                D.check_call(f"{path}:{s.lineno}", name, defs, params, out)
                assert name not in sk.blocks, f"{where}: {name} is called twice"
                b = Block(name, params, out)
                b.place = "unit" if depth == 2 else "post" if len(sk.tiles) == 2 else "pre" if sk.heads[0] or not has_heads else "outer"
                sk.blocks[name] = b
    has_heads = any(isinstance(n, ast.For) and n.iter.func.id == "each" for n in ast.walk(kernel))
    walk(kernel.body, 0)
    formulas = {n for n, (_, _, form) in defs.items() if form == "formula"}
    assert len(sk.tiles) == 2 and formulas <= set(sk.blocks), "two loops over pieces, every formula block called once"
    fuse(sk, sk.notes.pop("FUSE", {}), {n: d[0] for n, d in defs.items()})
    if sk.within:                                              # without a loop over heads: what the bounds depend on runs before the loop starts
        need = {sk.within[0]}
        for b in reversed(list(sk.blocks.values())):
            if need & set(b.writes):
                assert b.place in ("pre", "outer"), f"{b.name} writes {sk.within[0]} inside the loop that it bounds"
                b.place, need = "outer", need | set(b.params)
        assert need - {sk.within[0]}, f"nobody writes {sk.within[0]}"
    return sk


def pick(x, v):
    """A value, or the first case of [{"when": condition on the sizes, "use": value}, ...] that holds."""
    if isinstance(x, list) and x and isinstance(x[0], dict):
        return next(c["use"] for c in x if eval(c.get("when", "1"), ENV, v))
    return x


def load(path):
    return {b["name"]: b for b in json.loads(Path(path).read_text())["blocks"]}


def legal(sk, info, s, grid=TILE):
    """Block sizes allowed by the limits of all blocks: multiples of one tile, or the sizes listed in SIZES of the skeleton, up to the first one that covers the loop."""
    limits = [compile(x["expr"], "<limit>", "eval") for b in info.values() for x in b["limits"]]
    n = [eval(t[1], ENV, dict(s)) for t in sk.tiles]
    ok = {}
    for x in sk.grid(sk.tiles[0][2], n[0], grid):
        for y in sk.grid(sk.tiles[1][2], n[1], grid):
            v = sk.scope(s, {sk.tiles[0][2]: x, sk.tiles[1][2]: y})
            if all(eval(e, ENV, v) for e in limits):
                ok[x, y] = 1
    top = [min((k[i] for k in ok if k[i] >= n[i]), default=0) for i in (0, 1)]
    return [k for k in ok if all(k[i] <= max(top[i], n[i]) for i in (0, 1))]

# threads that wait for counters (outer/generate.py matrix_thread, steps/lag_generate.py sync = team): cell 64 says that a thread has failed
WAIT = '''@H.inline
def matrix_wait(cells, at, number):
    """Until cells[at] has reached number; ends as well if a thread has failed, or after so many polls that one must hang (then every thread is told to stop)."""
    waiting = 1
    spins = 0
    while waiting == 1:
        if H.atomic_load(cells[at]) >= number:
            waiting = 0
        elif H.atomic_load(cells[64]) != 0:
            waiting = 0
        elif spins > 50000000:
            H.atomic_store(cells[64], 1)
            waiting = 0
        else:
            spins = spins + 1
            H.pause()


'''
