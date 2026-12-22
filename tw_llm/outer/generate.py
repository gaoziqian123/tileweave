"""Serial program + block records (with the fields for the outer code) + one plan of the solver + block code -> one complete HexTile kernel.
usage: python3 generate.py <skeleton.py> <blocks.json> <plan.json> <S=256,...> <dir with <block>.py> <out kernel.py> [--rank 1]

No operator and no block name appears here.  Every instance of every block is enumerated in the order of the plan; from that list come
  * the verdict: a read before its write, or a slot refilled before its last reader, stops the program and names the dependence;
  * the waits: on every input that another queue produces, and on the last reader of a slot if nobody has waited for it yet;
  * the number of tickets kept per block.
A loop whose bounds are data (within= in the serial program) has a number of blocks that is known at run time only; the list is then made for every possible number
and the waits are the union.  Blocks outside the loop over heads run one after the other before the pipeline of a segment starts.
The two queues (DMA, matrix) run their jobs in the order of submission, so a job never waits for an earlier job of its own queue.
"""
import ast
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C
from check import check

QUEUE = {"transfer": "dma", "matrix": "hmx"}                     # the other engines run while the main thread waits
pad = lambda lines: ["    " + x for x in lines]
tidy = lambda e: ast.unparse(ast.parse(e, mode="eval"))           # no superfluous parentheses
# matrix_thread form: the cells, one cache line each, and the wait.  Every block of every unit has a number, in the order of the plan.
POSTED, DONE, STOPPED, WAIT = 0, 32, 64, '''@H.inline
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
safe = lambda n: n + "_" if n == "H" else n                      # H is the language module in the generated file


def apart(code, outer):
    """Block code whose local names cannot touch the outer code.  The compiler expands an @H.inline function with the names of its caller in reach: a local vector or array
    that has the name of a buffer of the caller is stored into that buffer, without a message if the shapes agree.  So in every function that is expanded into the outer code,
    directly or through another one, an assigned name that the outer code also uses gets the ending _in_<function>.  Parameters, H.* and keywords stay; without such a name the text stays
    as it is.  Workers start with their own names only.  Clashes between functions of the same block are in front of single/check.sh as well and are left alone."""
    fns, home = {}, {}
    for b, text in code.items():
        for f in ast.parse(text).body:
            if isinstance(f, ast.FunctionDef):
                fns[f.name], home[f.name] = f, b
    calls = lambda tree: [n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in fns]
    names = lambda tree: {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.arg for n in ast.walk(tree) if isinstance(n, ast.arg)}
    main = ast.parse(outer)
    reach, todo = [], calls(main)
    while todo:
        if (f := todo.pop()) not in reach:
            reach.append(f)
            todo += calls(fns[f])
    taken, edits = names(main) | set(fns), {b: [] for b in code}
    used = taken.union(*map(names, fns.values()))
    for f in reach:
        mine = {a.arg for a in fns[f].args.args}
        own = {n.id for n in ast.walk(fns[f]) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} - mine
        loose = sorted(n.id for n in ast.walk(ast.Module(fns[f].body, [])) if isinstance(n, ast.Name) and n.id not in own | mine | set(fns) | {"H", "range"})
        if loose:
            raise SystemExit(f"块 {home[f]}：函数 {f} 用了 {loose[0]}，它不是参数，也没有在函数里赋值")
        new = {}
        for n in sorted(own & taken):
            new[n] = f"{n}_in_{f}"
            while new[n] in used:
                new[n] += "_"
            used.add(new[n])
        edits[home[f]] += [(n.lineno, n.col_offset, n.id, new[n.id]) for n in ast.walk(fns[f]) if isinstance(n, ast.Name) and n.id in new]
    out = {}
    for b, text in code.items():
        lines = text.split("\n")
        for i, at, a, z in sorted(edits[b], reverse=True):           # columns count bytes
            x = lines[i - 1].encode()
            assert x[at:at + len(a)] == a.encode()
            lines[i - 1] = (x[:at] + z.encode() + x[at + len(a):]).decode()
        out[b] = "\n".join(lines)
    return out


class Outer:
    def __init__(self, sk, info, plan, code):
        self.sk, self.info, self.code, self.lags = sk, info, code, [s["delay"] for s in plan["steps"]]
        self.steps = [s["blocks"] for s in plan["steps"]]
        self.outer = [b for b, x in sk.blocks.items() if x.place == "outer"]
        assert sorted(sum(self.steps, []) + self.outer) == sorted(sk.blocks), "the plan must hold every block once"
        self.v = sk.scope(plan["shape"], plan["tiles"])
        (self.q, qn, self.Q), (self.k, kn, self.K) = sk.tiles
        self.total, self.hv = {self.q: qn, self.k: kn}, sk.heads[0]
        value = lambda e: eval(e, C.ENV, self.v)
        self.most, self.heads = C.ceildiv(value(kn), self.v[self.K]), value(sk.heads[1])                                  # K/V blocks of the whole loop
        self.full = {x for x, t in ((self.q, self.Q), (self.k, self.K)) if value(self.total[x]) % self.v[t] == 0}       # never a short block
        if sk.within:
            assert self.v[self.K] % sk.within[1] == 0, f"{self.K} must be a multiple of the grid {sk.within[1]}"
            self.full -= {self.k}
        self.buf = {n: C.pick(x, self.v) for r in info.values() for n, x in r["buffers"].items()}
        self.slots = {n: sk.notes["FIXED_SLOTS"].get(n, 1) for n in self.buf} | {w: n for ws, n in plan["ring_slots"].items() for w in ws.split("+")}
        self.writer = {w: b for b, x in sk.blocks.items() for w in x.writes if w in self.buf}
        self.first = {w: next((b for b in sk.writers(w) if sk.blocks[b].place == "unit"), self.writer[w]) for w in self.writer}      # the block that starts a new version
        self.ups = {w: [b for b in sk.writers(w) if sk.blocks[b].place == sk.blocks[self.first[w]].place] for w in self.writer}                # and the blocks that go on with it in place
        for w, bs in self.ups.items():
            if any(w not in sk.blocks[b].params for b in bs[1:]):
                raise SystemExit(f"{bs} 都写 {w}：第二个起要把它也列在参数里（原地更新）")
            if sk.initial(w) and (self.slots[w] != 1 or sk.heads[0]):
                raise SystemExit(f"这个程序不会写：{w} 的初值由 {sk.initial(w)} 写，它只能有 1 份，而且两层循环之间不能再有 each 循环")
        self.readers = {w: [b for b, x in sk.blocks.items() if w in x.params] for w in self.buf}
        self.calls = {b: ast.parse(C.pick(r["call"], self.v), mode="eval").body for b, r in info.items() if "call" in r}
        whole = {a.args[0].id for c in self.calls.values() for a in c.args if isinstance(a, ast.Call) and a.func.id == "slots"}
        self.ring = {n for n in self.buf if self.slots[n] > 1 or n in whole}                     # buffers with a slot axis
        self.ahead = set(sk.notes["AHEAD"])
        assert all(sk.blocks[b].place == "pre" for b in self.ahead)
        # same data for every head and a slot for every block: fetched for the first head only
        self.once = {b for b, x in sk.blocks.items() if x.place == "unit" and self.hv and self.hv not in x.params and not any(p in self.writer for p in x.params)
                     and all(w in self.buf and self.most <= sk.notes["FIXED_SLOTS"].get(w, 0) for w in x.writes)}
        # read only by jobs that write a DDR tensor: nobody waits for these at the end of a segment, so their slots go on counting in the next one
        self.carry = {w for w, rs in self.readers.items() if w in self.writer and self.kind(self.writer[w]) == "head" and all(self.queue(r) and not self.onchip(r) for r in rs)}
        self.scales, self.reason = None, None
        if "matrix_thread" in C.OUTER:
            x = C.matrix_thread(sk, info, self.v)
            self.scales, self.reason = (x, None) if isinstance(x, list) else (None, x)
        self.place = {b: (n, lag) for n, (b, lag) in enumerate((b, lag) for bs, lag in zip(self.steps, self.lags) for b in bs if self.queue(b) == "hmx")}        # of the matrix blocks in one step
        self.analyse()

    def queue(self, b): return QUEUE.get(self.info[b]["engine"])
    def onchip(self, b): return [w for w in self.sk.blocks[b].writes if w in self.buf]
    def kind(self, b): return "outer" if b in self.outer else "once" if b in self.once else "unit" if self.sk.blocks[b].place == "unit" else "head"
    def carries(self, b): return any(w in self.carry for w in (*self.onchip(b), *self.sk.blocks[b].params))

    # ---- the plan, instance by instance ----
    def unit(self, b, i): return i if self.kind(b) != "head" else i * self.nb + (self.nb - 1 if self.sk.blocks[b].place == "post" else 0)
    def version(self, w, u): return {"unit": u, "once": u % self.nb, "head": u // self.nb}[self.kind(self.writer[w])]

    def runs(self, b, u):
        """Number of the instance of b that runs at unit u, or None."""
        h, j = divmod(u, self.nb)
        ok = {"unit": self.kind(b) == "unit" or h == 0, "pre": j == 0, "post": j == self.nb - 1}[self.sk.blocks[b].place]
        i = (h + (b in self.ahead)) if self.kind(b) == "head" else u
        return i if ok and (self.kind(b) != "head" or i < self.heads) else None

    def analyse(self):
        # waits: {block: [(block waited for, slots back, buffer)]}; first the inputs, then refills that the inputs of other blocks do not cover
        self.waits, known = {b: [] for b in self.sk.blocks}, None
        for b, x in self.sk.blocks.items():
            for w in x.params:
                for p, back in self.sk.source(b, w) if w in self.writer else ():
                    if (p not in self.outer or b in self.outer) and self.queue(p) not in (None, self.queue(b)) and p not in [y[0] for y in self.waits[b]]:
                        self.waits[b].append((p, back, w))
        for b in self.outer:                                       # everything they touch is free when a segment starts, and stays until it ends
            assert all(self.slots[w] == 1 for w in self.onchip(b)), f"{b}: one slot for its buffers"
        while known != (known := sum(map(len, self.waits.values()))):      # a wait that one number of blocks needs is there for all numbers
            self.tickets, self.drain = {b: 1 for b in self.sk.blocks if self.queue(b)}, False
            for self.nb in range(1, self.most + 1) if self.sk.within else [self.most]:
                self.look()

    def look(self):
        """One number of K/V blocks."""
        units, at = self.heads * self.nb, {(b, 0): -1 for b in self.ahead}
        for c in range(units + max(self.lags)):
            for bs, lag in zip(self.steps, self.lags):
                for b in bs:
                    if 0 <= c - lag < units and (i := self.runs(b, c - lag)) is not None:
                        at[b, i] = len(at)
        uses, origin = {}, {}                                      # (buffer, version) -> instances that read it; (buffer, reading instance) -> instance that wrote what it reads
        for b, i in at:
            u = self.unit(b, i)
            for w in self.sk.blocks[b].params:
                if w not in self.writer or self.writer[w] in self.outer:
                    continue
                (p, back), *start = self.sk.source(b, w)
                if back and u % self.nb == 0 and not start:        # a state that starts again here
                    continue
                j = self.version(w, u - back)
                uses.setdefault((w, j), []).append((b, i))
                origin[w, (b, i)] = (start[0][0], u // self.nb) if back and u % self.nb == 0 else (p, j)
        where = lambda u: (f"{self.hv}={u // self.nb}，" if self.hv else "") + f"第 {u % self.nb} 段" + (f"，共 {self.nb} 段" if self.sk.within else "")
        say = lambda b, i: f" {b}（{where(self.unit(b, i))}）"
        for (w, j), rs in uses.items():
            p, n, ups = self.first[w], self.slots[w], self.ups[w]
            for r in rs:
                o = origin[w, r]
                if at[o] > at[r]:
                    raise SystemExit(f"排法不可执行：{say(*r).strip()}要读 {w}，但写它的{say(*o)}排在后面")
                if o[0] in ups[:-1] and r[0] != (nxt := ups[ups.index(o[0]) + 1]):       # reads a value that the next block updates in place
                    if at[r] > at[nxt, j]:
                        raise SystemExit(f"排法不可执行：{say(nxt, j).strip()}要就地改写 {w}，但{say(*r)}还没读它")
                    if self.queue(r[0]) not in (None, self.queue(nxt)):
                        raise SystemExit(f"这个程序不会写：{nxt} 就地改写 {w} 之前要等 {r[0]} 读完")
                if at[r] > at.get((p, j + n), len(at)):
                    raise SystemExit(f"排法不可执行：{w} 只有 {n} 份，{say(p, j + n).strip()} 要重写其中一份，但{say(*r)}还没读它")
        waited = {}
        for (w, j), rs in uses.items():
            for r in rs:
                o = origin[w, r]
                if any(y[0] == o[0] and y[2] == w for y in self.waits[r[0]]):
                    waited.setdefault(o, []).append(at[r])
        tickets = self.tickets
        for p in self.sk.blocks:
            for w in (w for w in self.onchip(p) if p == self.first[w]) if p not in self.outer else ():
                for r in {r for r in self.readers[w] if self.queue(r) not in (None, self.queue(p))}:
                    pairs = [(r, i, at[p, j + self.slots[w]]) for (x, j), rs in uses.items() if x == w and (p, j + self.slots[w]) in at for r_, i in rs if r_ == r]
                    open_ = [(r_, i, t) for r_, i, t in pairs if min(waited.get((r_, i), [len(at)])) > t]
                    there = (r, self.slots[w], w) in self.waits[p]
                    if open_ or w in self.carry or there:
                        if self.kind(r) != self.kind(p):
                            raise SystemExit(f"这个程序不会写：{p} 重写 {w} 之前等 {r}，两者不在同一层循环")
                        if not there:
                            self.waits[p].append((r, self.slots[w], w))
                        tickets[r] = max(tickets[r], self.slots[w])
                        for r_, i, t in pairs:
                            waited.setdefault((r_, i), []).append(t)
        for b, n in tickets.items():                               # a ticket is kept until its last wait
            while any(at[b, i + n] < t for (x, i), ts in waited.items() if x == b and (b, i + n) in at for t in ts):
                n += 1
            tickets[b] = n
        self.last = []
        # at the end of a segment: everything is known to be finished, except the jobs that write DDR
        for q in set(QUEUE.values()):
            jobs = sorted((t, b, i) for (b, i), t in at.items() if self.queue(b) == q and not self.carries(b))
            self.drain |= bool(jobs) and jobs[-1][1:] not in waited
            if self.scales is not None and jobs and jobs[-1][1:] not in waited:       # this job instead of everything: the matrix thread does not end before the last segment
                self.last.append(jobs[-1][1])
        self.order = sorted(at, key=at.get)

    # ---- text ----
    def index(self, w, b):
        """Which version of w block b touches, as text."""
        if w in self.carry:
            return "done"
        kind = self.kind(self.writer[w])
        if kind == "outer":
            return "0"
        back = kind == "unit" and w in self.sk.states and w in self.sk.blocks[b].params and b == self.writer[w]
        return {"unit": "unit", "once": "part", "head": self.head(b) if b == self.writer[w] else self.hv or "0"}[kind] + (" - 1" if back else "")

    def head(self, b): return f"next_{self.hv}" if b in self.ahead else self.hv or "0"
    def slot(self, w, b, i=None):
        i, n = i or (self.index(w, b) if w in self.writer else "0"), self.slots[w]
        return "0" if n == 1 else f"{i} % {n}" if i.isidentifier() else f"({i}) % {n}"
    def view(self, w, b, i=None): return f"{w}[{self.slot(w, b, i)}]" if w in self.ring else w

    def text(self, e, b=None, names={}):
        """A formula of the block records as HexTile text."""
        me = self

        class T(ast.NodeTransformer):
            def visit_Name(self, n):
                x = n.id
                if x in names:
                    t = names[x]
                elif x in me.buf:
                    t = me.view(x, b)
                elif x in me.full:
                    t = {me.q: me.Q, me.k: me.K}[x]
                else:
                    t = me.head(b) if x == me.hv else safe(x)
                return ast.parse(t, mode="eval").body

            def visit_Call(self, n):
                f, a = n.func.id, n.args
                if f in ("start", "slots", "slot", "layout", "window"):
                    x = a[0].id
                    if f == "window":                              # the columns of this block, in a buffer that holds the whole loop
                        k = a[1].id
                        n = names.get(k, {me.q: me.Q, me.k: me.K}[k] if k in me.full else k)
                        one = ", ".join([me.slot(x, b)] * (x in me.ring) + [":"] * (len(me.buf[x]["shape"]) - 1) + [f"{k}_start:{k}_start + {n}"])
                        return ast.parse(f"{x}[{one}]", mode="eval").body
                    return ast.parse({"start": f"{x}_start", "slots": x, "slot": me.slot(x, b) if f == "slot" else "", "layout": me.buf.get(x, {}).get("layout", "").upper()}[f], mode="eval").body
                return ast.Call(ast.parse("H." + f, mode="eval").body, [self.visit(x) for x in a], [])
        return ast.unparse(T().visit(ast.parse(e if isinstance(e, str) else ast.unparse(e), mode="eval").body))     # a fresh tree: T changes it in place

    def actual(self, e, b):
        """An extent of a buffer for the block at hand instead of a full one."""
        return self.text(str(e), b, {t: t if x in self.full else x for x, t in ((self.q, self.Q), (self.k, self.K))})

    def number(self, text):
        """Value of a formula in HexTile text."""
        return eval(text.replace("H.", "").replace("H_", "H"), C.ENV, self.v)

    def transfer(self, b):
        r, x = self.info[b], self.sk.blocks[b]
        t, = [n for n in (*x.params, *x.writes) if n in self.sk.types]
        w, = [n for n in (*x.params, *x.writes) if n in self.buf]
        size, (kind, dims) = C.TYPES[self.buf[w]["type"]], self.sk.types[t]
        ddr, chip, at, cells = [], [], "", []                     # cells: (count, extent in DDR, extent on chip, whole) of every axis that is kept
        shape = [self.text(s) for s in self.buf[w]["shape"]]
        for d, e in zip(dims, r["region"]):
            n = self.text(d)
            if e == ":":
                start, count = "0", n
            elif isinstance(e, list):
                start, count = (self.text(y, b) for y in e)
            elif e == self.hv:
                start, count = self.head(b), None
            else:
                start, count = f"{e}_start", self.text(e)
            at = f"({at}) * {n} + {start}" if at and start != "0" else f"({at}) * {n}" if at else start
            ddr.append(start if count is None else ":" if e == ":" else f"{start}:{start} + {count}")
            if count is not None:
                same = e == ":" and self.number(n) == self.number(shape[len(cells)])                       # the buffer may be padded
                cells.append((count, n, shape[len(cells)], same))
                chip.append(":" if same else f":{count}")
        k = len(cells) - 1                                        # axes after k are whole on both sides: one row of the copy
        while k > 1 and cells[k][3]:
            k -= 1
        k = max(k, 1)
        if not all(c[3] for c in cells[1:k]):                      # the axes between the first and the row are whole on both sides: more rows with the same stride
            raise SystemExit(f"块 {b}：这个区域不是一次二维搬运")
        mul = lambda xs: " * ".join(x if re.fullmatch(r"[\w.]+(\(.*\))?", x) else f"({x})" for x in xs)
        row, far, near = (mul([c[i] for c in cells[k:]]) for i in (0, 1, 2))
        rows = cells[0][0] if k == 1 else mul([c[0] for c in cells[:k]])            # one axis: as before
        one = dict(ddr=(f"{t}[{', '.join(ddr)}]", tidy(f"({at}) * {size}"), f"{far} * {size}"),
                   chip=(f"{w}[{', '.join([self.slot(w, b)] * (w in self.ring) + chip)}]", f"{self.slot(w, b)} * {mul(shape)} * {size}" if w in self.ring and self.slots[w] > 1 else "0", f"{near} * {size}"))
        src, dst = ("ddr", "chip") if t in x.params else ("chip", "ddr")
        return [f"{self.ticket(b)} = H.dma_submit(", f"    dst={one[dst][0]}, src={one[src][0]},", f"    rows={rows}, row_elements={row},",
                f"    src_offset={one[src][1]}, src_stride={one[src][2]},", f"    dst_offset={one[dst][1]}, dst_stride={one[dst][2]})"]

    def matrix(self, b):
        r, x = self.info[b], self.sk.blocks[b]
        if self.scales is not None:
            return [f"H.atomic_store(matrix_cells[{POSTED}], {self.count(b, 'step')})"]
        if C.products(r):
            return self.batch(b)
        dst, = self.onchip(b)
        m, n = (self.actual(e, b) for e in self.buf[dst]["shape"])
        args = [f"dst={self.view(dst, b, 'unit') if dst in self.sk.states else self.view(dst, b)}"]
        size = f"valid_m={m}, valid_n={n}"
        if "product" in r:
            lhs, rhs = r["product"]
            args += [f"lhs={self.view(lhs, b)}", f"rhs={self.view(rhs, b)}"] + ["transpose_rhs=True"] * (self.buf[rhs]["layout"] == "tile_rows_t")
            size += f", valid_k={self.actual(self.buf[lhs]['shape'][1], b)}"
        size += f", scale={eval(str(r['scale']), {'sqrt': lambda y: y ** 0.5}, self.v)!r}" if "scale" in r else ""
        submit = lambda a: [f"{self.ticket(b)} = H.hmx_submit({', '.join(a)},", f"    {size})"]
        if "diag" not in r:
            return submit(args)
        more = args + [f"prefix=({self.view(r['diag'][0], b)}, {self.view(r['diag'][1], b)})"]
        if r["diag"][1] != dst:
            return submit(more)
        first = submit(args)                                       # a state: the first block of a head has no old value
        return first if self.most == 1 else ["if part == 0:", *pad(first), "else:", *pad(submit(more))]

    # ---- matrix_thread form ----
    def count(self, b, step):
        """Number of the run of matrix block b in this step of the loop."""
        n, _ = self.place[b]
        return f"(segment * {self.length()} + {step}) * {len(self.place)} + {n + 1}"

    def length(self): return f"(units + {max(self.lags)})" if max(self.lags) else "units"

    def wait(self, p, back=0, i=None):
        """Wait for the instance of p that self.ticket(p, back, i) names."""
        if self.scales is None or self.queue(p) != "hmx":
            return f"H.wait_{self.queue(p)}({self.ticket(p, back, i)})"
        i = i or {"unit": "unit", "once": "part", "head": self.head(p)}[self.kind(p)]
        i = f"{i} - {back}" if back else i
        if self.kind(p) == "head":                                 # runs in the first or the last unit of its head
            i = " + ".join([f"({i}) * parts"] * (i != "0") + ["parts - 1"] * (self.sk.blocks[p].place == "post")) or "0"
        return f"matrix_wait(matrix_cells, {DONE}, {self.count(p, f'{i} + {self.place[p][1]}' if self.place[p][1] else i)})"

    def finished(self, b):
        """Wait for the last instance of b in a segment."""
        heads = safe(self.sk.heads[1])
        return self.wait(b, 0, {"unit": "(units - 1)", "once": "(parts - 1)", "head": f"({heads} - 1)" if self.hv else "0"}[self.kind(b)])

    def thread(self, sizes):
        """The job of the matrix thread: the loop of the kernel with the products only.  -> (text of the function, its arguments)"""
        loop = []
        for bs, lag in zip(self.steps, self.lags):
            body = []
            for b in (b for b in bs if b in self.place):
                one = [f"matrix_wait(matrix_cells, {POSTED}, {self.count(b, 'step')})", f"if H.atomic_load(matrix_cells[{STOPPED}]) == 0:", *pad(self.batch(b)), f"    H.atomic_store(matrix_cells[{DONE}], {self.count(b, 'step')})"]
                cond = f"{self.hv} == 0" if b in self.once else {"unit": None, "pre": "part == 0", "post": "part == parts - 1"}[self.sk.blocks[b].place]
                body += [f"# {b}"] + ([f"if {cond}:", *pad(one)] if cond else one)
            if body:
                loop += [f"if step >= {lag} and step - {lag} < units:" if lag else "if step < units:", *pad(self.define(body, lag) + body)]
        has = lambda n: any(re.search(rf"\b{n}\b", x) for x in loop)
        seg = self.lengths(self.q, "segment", self.Q, has) + [f"for step in H.serial(0, {self.length()}):", *pad(loop)]
        body = [f"for segment in H.serial(0, H.ceildiv({self.text(self.total[self.q])}, {self.Q})):", *pad(seg)]
        used = {n.id for n in ast.walk(ast.parse("\n".join(body))) if isinstance(n, ast.Name)}
        args = [x for x in (*self.buf, *self.scale_names(), "matrix_cells", *sizes, "parts", "units") if x in used]
        return f'{WAIT}@H.worker(nonalias="allocations")\ndef matrix_thread(tid, nworkers, {", ".join(args)}):\n' + "\n".join(pad(body)) + "\n\n\n", args

    def scale_names(self): return [f"matrix_scale_{i}" for i in range(len(self.scales))]

    def batch(self, b):
        """Several products, for every index of a loop variable: one job of the matrix queue."""
        r, out, tiled = self.info[b], [], {self.q: self.Q, self.k: self.K}
        each = r.get("each")
        loops = each if isinstance(each, list) else [each] if each else []
        names = ["one" if e in tiled else f"part_{i}" for i, e in enumerate(loops)]

        def operand(e):
            w, cut = C.part(e)
            at = [self.slot(w, b)] * (w in self.ring) + [names[i] for i in C.lead(self.buf[w]["shape"][:-2], loops, tiled)] + [f"{x}:{y}" for x, y in cut or ()]
            return f"{w}[{', '.join(at)}]" if at else w
        for q in r["products"] if self.scales is not None else ():
            s = float(eval(str(q.get("scale", 1)), {"sqrt": lambda y: y ** 0.5}, self.v))
            out.append(f"H.hmx_product(dst={operand(q['dst'])}, lhs={operand(q['lhs'])}, rhs={operand(q['rhs'])}, scales={self.scale_names()[self.scales.index(s)]}[0:128])")
        for q in r["products"] if self.scales is None else ():
            w, cut = C.part(q["rhs"])
            lay = self.buf[w]["layout"]
            more = {"tile_rows_t": ["transpose_rhs=True"], "tile_rows": ['rhs_tile_interpretation="row_bytes"']}.get(lay, [])       # one tile in row order
            more += [f"scale={eval(str(q['scale']), {'sqrt': lambda y: y ** 0.5}, self.v)!r}"] if "scale" in q else []
            out.append(f"H.hmx_submit(dst={operand(q['dst'])}, lhs={operand(q['lhs'])}, rhs={operand(q['rhs'])}, {', '.join([*more, 'mma_mode=' + chr(34) + 'shallow' + chr(34)])})")
        if self.scales is None:
            out[-1] = f"{self.ticket(b)} = {out[-1]}"
        for n, e in reversed(list(zip(names, loops))):
            out = [f"for {n} in H.serial({self.text(str(e), b)}):", *pad(out)]
        return ["with H.hmx_batch():" if self.scales is None else "with H.hmx_sequence():", *pad(out)]

    def call(self, b):
        c, f = self.calls[b], self.calls[b].func.id
        fn = next((n for n in ast.parse(self.code[b]).body if n.name == f), None)
        worker = fn is not None and ast.unparse(fn.decorator_list[0]) == "H.worker"
        if fn is None or len(fn.args.args) - 2 * worker != len(c.args):
            raise SystemExit(f"块 {b}：代码里没有参数个数相符的函数 {f}")
        reset = [w for w in self.onchip(b) if w in self.sk.states]
        out = ["if part == 0:"] + [f"    H.fill({self.view(w, b)}, {float(self.buf[w]['init'])})" for w in reset] if reset else []

        def special(left, names):                                  # full blocks get the constant, so that the compiler can specialise them
            if not left:
                args = [self.text(a, b, names) for a in c.args]
                return [f"H.work_run({', '.join([f, 'threads', *args])})" if worker else f"{f}({', '.join(args)})"]
            x, t = left[0]
            return [f"if {x} == {t}:", *pad(special(left[1:], {**names, x: t})), "else:", *pad(special(left[1:], names))]
        used = {n.id for a in c.args if not (isinstance(a, ast.Call) and a.func.id == "start") for n in ast.walk(a) if isinstance(n, ast.Name)}
        return out + special([(x, t) for x, t in ((self.q, self.Q), (self.k, self.K)) if worker and x in used - self.full], {})

    def ticket(self, b, back=0, i=None):
        i = i or ("done" if self.carries(b) else {"outer": "0", "unit": "unit", "once": "part", "head": self.head(b)}[self.kind(b)])
        i = f"{i} - {back}" if back else i
        return f"{b}_job[{'0' if self.tickets[b] == 1 else f'({i}) % {self.tickets[b]}' if back else f'{i} % {self.tickets[b]}'}]"

    def block(self, b):
        """One block: its waits, then its submission or call."""
        out = []
        for p, back, w in self.waits[b]:
            if back is None:                                       # the block that filled the buffer before the loop
                out += ["if part == 0:", f"    {self.wait(p, 0, self.hv or '0')}  # {w} 的初值"]
                continue
            i = "done" if w in self.carry else self.index(w, b) if not back else {"unit": "unit", "head": self.head(b)}[self.kind(b)]
            wait = self.wait(p, back, i)
            out += [f"if {i} >= {back}:", f"    {wait}  # {w} 的这一份上次的读者"] if back else [f"{wait}  # {w}"]
        e = self.info[b]["engine"]
        out += self.transfer(b) if e == "transfer" else self.matrix(b) if e == "matrix" else self.call(b)
        if b in self.ahead:
            out = [f"next_{self.hv} = {self.hv} + 1", f"if next_{self.hv} < {safe(self.sk.heads[1])}:", *pad(out)]
        cond = "h0" if b in self.once else {"outer": None, "unit": None, "pre": "part == 0", "post": "part == parts - 1"}[self.sk.blocks[b].place]
        cond = f"{self.hv} == 0" if cond == "h0" else cond
        return [f"# {b}"] + ([f"if {cond}:", *pad(out)] if cond else out)

    def define(self, body, lag):
        """The loop variables that the lines of one step use."""
        has = lambda n: any(re.search(rf"\b{n}\b", x.split("  #")[0]) for x in body)
        out = [f"unit = step - {lag}" if lag else "unit = step"]
        if self.hv and (has(self.hv) or has("done")):
            out.append(f"{self.hv} = unit // parts")
        if has("done"):
            out.append(f"done = segment * {safe(self.sk.heads[1]) + ' + ' + self.hv if self.hv else 1}")
        if has("part") or has(self.k) or has(f"{self.k}_start"):
            out.append("part = unit % parts" if self.hv else "part = unit")
        return out + self.lengths(self.k, "part", self.K, has)

    def lengths(self, x, i, t, has):
        short = has(x) and x not in self.full
        bound = self.sk.within and x == self.k
        return ([f"{x}_start = {f'{x}_first + ' if bound else ''}{i} * {t}"] if short or has(f"{x}_start") else []) + (
            [f"{x} = H.min({t}, {f'{x}_last' if bound else self.text(self.total[x])} - {x}_start)"] if short else [])

    def bounds(self):
        """Numbers of K/V blocks and units; with data as bounds they are computed at the start of every segment, after the blocks that the bounds come from."""
        units = f"units = {safe(self.sk.heads[1]) + ' * ' if self.hv else ''}parts"
        total = self.text(self.total[self.k])
        if not self.sk.within:
            return [f"parts = H.ceildiv({total}, {self.K})", units]
        (w, g), k = self.sk.within, self.k
        keep = lambda n, e: f'{n} = H.scalar("int32", {e})'        # read once: the compiler would repeat the load in every check
        return [f"# {w}：向外取整到 {g} 的倍数，至少一段", keep(f"{k}_first", f"{w}[0] // {g} * {g}"),
                keep(f"{k}_last", f"H.min(H.max(H.align_up({w}[1], {g}), {k}_first + {g}), {total})"), keep("parts", f"H.ceildiv({k}_last - {k}_first, {self.K})"), units]

    def kernel(self, title):
        sk, v, loop = self.sk, self.v, []
        for bs, lag in zip(self.steps, self.lags):
            body = [y for b in bs for y in self.block(b)]
            body = self.define(body, lag) + body
            loop += [f"if step >= {lag} and step - {lag} < units:" if lag else "if step < units:", *pad(body)]
        seg = []
        # transfers that need nothing come first, so that the first head is on its way while the other outer blocks run
        free = [b for b in self.outer if self.queue(b) and not self.waits[b]]
        for b in free:
            seg += self.block(b)
        for b in sk.notes["AHEAD"]:
            seg += [f"# {b}：第一个 head", f"next_{self.hv} = 0", *self.transfer(b)]
        for b in self.outer:
            seg += self.block(b) if b not in free else []
        for b in self.outer:
            if self.queue(b) and not any(b == y[0] for x in self.outer for y in self.waits[x]):
                seg.append(f"H.wait_{self.queue(b)}({self.ticket(b)})  # {self.onchip(b)[0]}")
        seg += self.bounds() if sk.within else []
        clear = [] if self.q in self.full else sk.notes["CLEAR_ON_SHORT"]
        assert not any(self.writer[w] in self.outer for w in clear), "CLEAR_ON_SHORT: the outer blocks have filled their buffers already"
        if clear:
            seg += [f"if {self.q} < {self.Q}:"]
            for w in clear:                                        # whole tile rows of the short segment
                rows = self.text(self.buf[w]["shape"][0], None, {self.Q: f"H.align_up({self.q}, 32)"})
                seg += [f"    for s in H.serial({self.slots[w]}):", f"        H.fill({w}[s, :{rows}, :], 0)"] if w in self.ring else [f"    H.fill({w}[:{rows}, :], 0)"]
        seg += [f"for step in H.serial(0, units + {max(self.lags)}):" if max(self.lags) else "for step in H.serial(0, units):", *pad(loop)] + (["H.drain()"] * self.drain if self.scales is None else [self.finished(b) for b in self.last])
        has = lambda n: any(re.search(rf"\b{n}\b", x.split("  #")[0]) for x in seg)
        sizes = ", ".join(f"{safe(n)}={v[n]}" for n in (*sk.shape, *sk.derived, self.Q, self.K, "threads"))
        shape = lambda w: "(" + ", ".join([str(self.slots[w])] * (w in self.ring) + [self.text(s) for s in self.buf[w]["shape"]]) + ("," if len(self.buf[w]["shape"]) == 1 else "") + ")"
        marks = {t: self.layout_of(t).upper() for t in sk.tensors} | {w: x["layout"].upper() for w, x in self.buf.items() if x["layout"] != "diag"}
        body = [] if sk.within else self.bounds()
        body += [f'{w} = H.alloc_vtcm({shape(w)}, "{x["type"]}")' for w, x in self.buf.items()]
        body += ["H.annotate_layout({" + ", ".join(f"{w}: {x}" for w, x in marks.items()) + "})"]
        body += [f"H.fill({w}, 0)" for w, x in self.buf.items() if x["layout"] == "diag"]
        body += [f'{b}_job = H.alloc_ticket_array({n}, engine="{self.queue(b)}")' for b, n in self.tickets.items() if self.scales is None or b not in self.place]
        body += [f"for segment in H.serial(0, H.ceildiv({self.text(self.total[self.q])}, {self.Q})):", *pad(self.lengths(self.q, "segment", self.Q, has) + seg), "H.drain()"]
        work = ""
        if self.scales is not None:
            names = [safe(n) for n in (*sk.shape, *sk.derived, self.Q, self.K, "threads")]
            work, args = self.thread(names)
            at = next(i for i, x in enumerate(body) if x.startswith("H.annotate_layout("))
            more = [f'{n} = H.alloc_vtcm((128,), "float16")' for n in self.scale_names()] + ['matrix_cells = H.alloc_ddr((96,), "int32")']
            body[at] = body[at].removesuffix("})") + "".join(f", {n}: ROWS" for n in self.scale_names()) + "})"
            start = ["H.fill(matrix_cells, 0)", *(f"H.hmx_scales({n}[0:128], {s!r})" for n, s in zip(self.scale_names(), self.scales)),
                     f"H.hmx_run(matrix_thread, {', '.join(args)}, cancel=matrix_cells[{STOPPED}])"]
            loop_at = next(i for i, x in enumerate(body) if x.startswith("for segment in "))
            # a thread that gave up leaves the cell STOPPED set: the region is then outside its buffer, and the kernel returns an error instead of wrong numbers
            end = ["H.wait_hmx_run()", f"stopped = H.select_scalar(H.atomic_load(matrix_cells[{STOPPED}]) != 0, 1, 0)",
                   f"H.hmx_scales({self.scale_names()[0]}[stopped * 128:stopped * 128 + 128], {self.scales[0]!r})", "H.drain()"]
            body = body[:at] + more + body[at:loop_at] + start + body[loop_at:-1] + end
            mine = {"matrix_wait", "matrix_thread", "matrix_cells", "stopped", "nworkers", "tid", *self.scale_names()}
            clash = mine & ({n.name for x in self.code.values() for n in ast.walk(ast.parse(x)) if isinstance(n, ast.FunctionDef)} | set(self.buf) | set(sk.tensors) | set(names))
            assert not clash, f"names of the matrix_thread form are used already: {clash}"
        lay = [f'{n.upper()} = H.layout.tile32(zip=2, tile_order="{o}"{", inner_transpose=True" if i else ""})' for n, (o, i) in C.TILED.items()]
        head = [f'"""{title}"""', "from __future__ import annotations", "", "from tilelang.hexagon import language as H", "", "ROWS = H.layout.row_major()", *lay, "", ""]
        sign = f"@H.prim_func\ndef {sk.kernel}({', '.join(f'{t}: H.Tensor' for t in sk.tensors)},\n{' ' * (len(sk.kernel) + 5)}{sizes}):\n"
        main = work + sign + "\n".join(pad(body)) + "\n"
        blocks = "".join(x.strip() + "\n\n\n" for x in apart(self.code, "\n".join(head) + "\n" + main).values())
        return "\n".join(head) + "\n" + blocks + main

    def layout_of(self, t):
        """A copy does not change the format: the DDR side has the layout of the buffer it is copied from or to."""
        for b, x in self.sk.blocks.items():
            if t in (*x.params, *x.writes) and self.info[b]["engine"] == "transfer":
                return next(self.buf[w]["layout"] for w in (*x.params, *x.writes) if w in self.buf)
        return "rows"

    def specs(self):
        """Argument tensor_specs of the HexTile compiler."""
        out = {}
        for t, (kind, dims) in self.sk.types.items():
            out[t] = dict(shape=[eval(d, C.ENV, self.v) for d in dims], dtype=kind)
            if self.layout_of(t) != "rows":
                o, i = C.TILED[self.layout_of(t)]
                out[t]["layout"] = f"tile32:2:{o}:{int(i)}:2048:2048:-:-:-"
        return out


def find(path, shape, rank=1):
    p = next((p for p in json.loads(Path(path).read_text())["plans"] if p["shape"] == shape), None)
    if p is None:
        raise SystemExit(f"{path} 里没有形状 {shape}")
    return {**p.get("top3", [p])[rank - 1], "shape": shape}


def generate(skeleton, blocks, plan, folder, out):
    sk = C.parse(skeleton)
    err, _ = check(sk, json.loads(Path(blocks).read_text()))
    info = C.load(blocks)
    if err or not all("buffers" in r for r in info.values()):
        raise SystemExit("\n".join(err) or "块信息里没有外层生成要用的字段")
    code = {b: (Path(folder) / f"{b}.py").read_text() for b, r in info.items() if "call" in r}
    o = Outer(sk, info, plan, code)
    show = {k: plan[k] for k in ("shape", "tiles", "ring_slots")} | dict(steps=[["+".join(s["blocks"]), s["delay"]] for s in plan["steps"]])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    form = "" if not C.OUTER else f"  Form: {'matrix_thread' if o.scales is not None else f'default ({o.reason})'}."
    out.write_text(o.kernel(f"Written by tileweave/tw_llm/outer/generate.py.  Plan: {json.dumps(show)}{form}"))
    out.with_suffix(".json").write_text(json.dumps(dict(entry=sk.kernel, tensor_specs=o.specs()), indent=1) + "\n")
    return o


if __name__ == "__main__":
    a = sys.argv[1:]
    rank = int(a[a.index("--rank") + 1]) if "--rank" in a else 1
    shape = {k: int(v) for k, v in (x.split("=") for x in a[3].split(","))}
    generate(a[0], a[1], find(a[2], shape, rank), a[4], a[5])
    print("OK", a[5])
