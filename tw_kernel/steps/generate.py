"""Step serial program + plan -> one HexTile kernel (the blocks: step_blocks.py).
usage: python3 generate.py <examples/case.py[:variant]> <plan.json> <out kernel.py> [--form resident|stepjob] [--rank 1 --tokens 960] [--arch v79|v81]

plan.json: one plan ({"stages", "groups", "form"}) or the output of solve.py (then --tokens and --rank pick one).
Forms (program.py):
  resident  one persistent H.work_run of the workers + one persistent H.hmx_run job as step master; workers wait for step k, run their actions,
            increment ARRIVE; the master waits until all have arrived for step k - 1, posts step k and runs the matrix blocks that follow
            step k - 1.  DMA is issued and joined by the workers (worker 0 for data of the whole group).
            Every vector block call is wrapped in `with H.outline():` (lowering rule region_outline: its own noinline C function, own
            register allocation; the lowering keeps it inline when it cannot prove the move).  Plan key "outline": "none" turns this off.
  stepjob   per step: H.hmx_run(the matrix blocks after the step before), H.work_run(the vector blocks of this step), H.wait_hmx_run();
            DMA by the main thread: joins before the step, issues after it.
The actions of every step come from program.layout() and are checked by program.check() before any text is written.  No block name here.
"""
import ast
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import program as P

pad = lambda lines, n=1: ["    " * n + x for x in lines]
SCALES = "H.hmx_scales(b.scales[0:128], 1.0)"                                          # once, before the first product
prologue = lambda m: [f"H.stack_budget({m.STACK})", "H.dma_lean_queue()"]            # of a worker; STACK: a number of the schedule file


class Gen:
    def __init__(self, pr, plan):
        self.pr, self.m, self.plan = pr, pr.m, plan
        self.L = pr.layout(plan)
        self.G, self.S = self.L.G, self.L.S
        self.batch = f"{self.G} * GROUP"
        self.form = plan.get("form", "resident")
        self.pro_end = 1 + len(self.L.pro) * self.G                 # index of the first steady step
        for n in (1, 2, 3, 4, 5):
            err = pr.check(plan, n)
            if err:
                raise SystemExit("排法不可执行：\n" + "\n".join(err[:10]))

    # ---- fields of one instance ----
    def z(self, a, c):
        """chunk of the instance as text; c = loop chunk text or None (= -1)"""
        if a.fixed is not None:
            return str(a.fixed)
        if c is None:
            return str(a.off - 1)
        return c if a.off == 0 else f"{c} + {a.off}" if a.off > 0 else f"{c} - {-a.off}"

    def const(self, t):
        try:
            return int(eval(t, {}))
        except Exception:
            return None

    def slot(self, zt):
        v = self.const(zt)
        return str(v % 2) if v is not None else "lp" if zt == "chunk" else "np" if zt == "chunk + 1" else f"({zt}) % 2"

    def fields(self, a, c, nxt=False):
        zt = self.z(a, c)
        v = self.const(zt)
        hb, n = ("nhb", "nn") if nxt else ("hb", "n")
        has = (f"nch > {v + 1}" if v is not None else f"{zt} + 1 < nch")
        start = str(64 * v) if v is not None and v >= 0 else "start" if zt == "chunk" else f"({zt}) * {self.m.CHUNK}"
        return dict(n=n, lp=self.slot(zt), bf=self.slot(zt), has_next=has, start=start, hb=hb, head=f"{hb} + tid")

    def cond(self, a, c):
        """condition text of an action in a step with loop chunk c (None = -1), or None = always; False = never"""
        zt = self.z(a, c)
        v = self.const(zt)
        if a.nxt:
            at = f"{c} + {a.off} == nch - 1" if a.off else f"{c} == nch - 1"
            return f"{at} and base + {self.batch} < {self.m.HEADS}"
        if a.when == "pre":
            return None
        if a.when == "base0":
            return "base == 0" if v is None or v < 1 else f"base == 0 and nch > {v}"
        if a.when == "last":
            return f"nch == {v + 1}" if v is not None else f"{zt} == nch - 1"
        if a.when == "prev":
            if v is not None:
                return None if v >= 0 else "base > 0"
            return f"{zt} >= 0 or base > 0" if a.off < 0 else None
        if v is not None:                                            # "in"
            return False if v < 0 else None if v == 0 else f"nch > {v}"
        return None if a.off <= 0 else f"{zt} < nch"

    def text(self, a, c):
        """one action as lines (without its condition)"""
        b, x = a.block, self.pr.blocks[a.block]
        f = self.fields(a, c, a.nxt)
        call = x["call"].format(**f)
        zt = self.z(a, c)
        t = f"t_{b}[g * 2 + {self.slot(zt)}]" if b in self.pr.chunk_fetch else f"t_{b}[g]"
        if a.kind == "call":
            if self.form == "resident" and self.plan.get("outline", "calls") == "calls":
                return ["with H.outline():", "    " + call]        # rule: each vector block call of the resident worker is its own C function
            return [call]
        if a.kind == "join":
            return [f"H.wait_dma({t})"]
        if a.kind == "issue":
            return [f"{t} = {call}"]
        raise ValueError(a.kind)

    def actions(self, acts, c):
        """the lines of one group's step: grouped by (who, condition)"""
        out, cur, body = [], None, []

        def flush():
            if not body:
                return
            who, cond, nxt = cur
            guard = [x for x in ("tid == 0" if who == "tid0" else "tid < nn" if nxt else "tid < n", cond) if x]
            out.extend([f"if {' and '.join(f'({g})' if ' or ' in g else g for g in guard)}:", *pad(body)])
        for a in acts:
            cd = self.cond(a, c)
            if cd is False:
                continue
            key = (a.who, cd, a.nxt)
            if key != cur:
                flush()
                cur, body = key, []
            if a.nxt and not any(x.startswith("nn = ") for x in out):
                pass
            body += self.text(a, c)
        flush()
        if any(a.nxt for a in acts):                                 # sizes of the next batch's group
            out = [f"ncount = H.min({self.batch}, {self.m.HEADS} - base - {self.batch})", f"nn = {self.split('ncount', 'g')}",
                   f"nhb = base + {self.batch} + {self.before('ncount', 'g')}"] + out
        return out

    def split(self, count, g):
        """heads of group g of a batch of `count` heads"""
        return f"({count} + {self.G - 1} - {g}) // {self.G}" if self.G > 1 else count

    def before(self, count, g):
        """heads of the groups before g"""
        if self.G == 1:
            return "0"
        terms = " + ".join(f"H.select_scalar({g} > {i}, ({count} + {self.G - 1 - i}) // {self.G}, 0)" for i in range(self.G - 1))
        return terms

    def group_head(self):
        return [f"n = {self.split('count', 'g')}", f"hb = base + {self.before('count', 'g')}"]

    # ---- resident form ----
    def steps_expr(self):
        return f"{self.pro_end} + {self.S * self.G} * nch" + (" + 1" if self.L.tail else "")

    def hmx_dispatch(self):
        """the matrix blocks of step s (those after step s - 1) as an if-chain; n_g of the batch in n0, n1, ..."""
        L, branches = self.L, []
        seq = [("pro", s, g) for s in L.pro for g in range(self.G)]
        for i, (_, s, g) in enumerate(seq):
            body = []
            for b, o in L.hmx[s]:
                if o - 1 >= 0:
                    body += [self.pr.blocks[b]["call"].format(n=f"n{g}", lp=str((o - 1) % 2)).replace("(b, g,", f"(b, {g},")]
            if body:
                branches.append((f"s == {i + 2}", body))
        steady = []
        for j in range(self.S * self.G):
            s, g = divmod(j, self.G)
            body = []
            for b, o in L.hmx[s]:
                n = f"n{g}" if o == 0 else f"H.select_scalar(cc + {o} < nch, n{g}, 0)"
                lp = "cc % 2" if o == 0 else f"(cc + {o}) % 2"
                body.append(self.pr.blocks[b]["call"].format(n=n, lp=lp).replace("(b, g,", f"(b, {g},"))
            if body:
                steady.append((f"jj == {j}", body))
        lines = []
        for k, (c, body) in enumerate(branches):
            lines += [f"{'if' if k == 0 else 'elif'} {c}:", *pad(body)]
        if steady:
            inner = [f"cc = (s - {self.pro_end + 1}) // {self.S * self.G}", f"jj = (s - {self.pro_end + 1}) % {self.S * self.G}"]
            for k, (c, body) in enumerate(steady):
                inner += [f"{'if' if k == 0 else 'elif'} {c}:", *pad(body)]
            lines += [f"{'elif' if lines else 'if'} s >= {self.pro_end + 1}:", *pad(inner)]
        return lines

    def counts(self):
        return [f"count = H.min({self.batch}, {self.m.HEADS} - base)"] + [f"n{g} = {self.split('count', str(g))}" for g in range(self.G)]

    def resident(self):
        m, L = self.m, self.L
        hmx = ["@H.worker(nonalias=\"allocations\")", "def job_hmx(tid, nworkers, b, st, nch, nhvx, skip):",
               '    """Step master: for step k wait until every worker has finished step k - 1, post step k, run the matrix blocks after step k - 1."""',
               f"    steps = {self.steps_expr()}", "    live = 1",
               f"    for base in H.serial(0, {m.HEADS}, {self.batch}):", *pad(self.counts(), 2),
               f"        kb = (base // ({self.batch})) * steps", "        for s in H.serial(steps):", "            k = kb + s", "            if live == 1:",
               *pad(["waiting = 1", "spins = 0", "while waiting == 1:", "    if H.atomic_load(st.ctl[ARRIVE]) >= nhvx * k:", "        waiting = 0",
                     "    elif H.atomic_load(st.ctl[ABORT]) != 0:", "        waiting = 0", "        live = 0", "    elif spins > SPIN_LIMIT:",
                     "        H.atomic_store(st.ctl[ABORT], 1)", "        waiting = 0", "        live = 0", "    else:", "        spins = spins + 1", "        H.pause()"], 4),
               "            H.atomic_store(st.ctl[GO], k + 1)", "            if live == 1:", *pad(self.hmx_dispatch(), 4)]
        tickets = [f't_{f} = H.alloc_ticket_array({2 * self.G if f in self.pr.chunk_fetch else self.G}, engine="dma")' for f in self.pr.fetch]
        tickets += [f't_{d} = H.alloc_ticket_array({self.G}, engine="dma")' for d in self.pr.store]
        arrive = "H.atomic_fetch_add(st.ctl[ARRIVE], 1)"
        body = [*self.counts(), f"kb = (base // ({self.batch})) * steps", "# step 0: start of the batch", "wait_step(st, kb)",
                f"for g in H.serial({self.G}):", *pad(self.group_head() + (self.actions(L.start, None) or ["pass"])), arrive]
        for i, s in enumerate(L.pro):
            body += [f"# prologue stage {s} (loop chunk -1)", f"for g in H.serial({self.G}):",
                     *pad(self.group_head() + [f"wait_step(st, kb + {1 + i * self.G} + g)"] + self.actions(L.stage[s, "pro"], None) + [arrive])]
        loop = ["start = chunk * 64", "lp = chunk % 2", "np = (chunk + 1) % 2", f"ks = kb + {self.pro_end} + chunk * {self.S * self.G}"]
        for s in range(self.S):
            loop += [f"# stage {s}: vector {self.plan['stages'][s].get('vector')}, matrix after it {self.plan['stages'][s].get('matrix')}", f"for g in H.serial({self.G}):",
                     *pad(self.group_head() + [f"wait_step(st, ks + {s * self.G} + g)"] + self.actions(L.stage[s, "steady"], "chunk") + [arrive])]
        body += ["for chunk in H.serial(nch):", *pad(loop)]
        if L.tail:
            body += ["# tail: the matrix blocks after the last step", f"wait_step(st, kb + steps - 1)", arrive]
        end = [f"for g in H.serial({self.G}):", *pad([f"H.wait_dma(t_{d}[g])" for d in self.pr.store])]
        hvx = ["@H.worker(nonalias=\"allocations\")", f"def job_hvx(tid, nworkers, b, st, {', '.join(m.TENSORS)}, nch, skip, nodma):",
               '    """One persistent worker per head of a group; the groups of a batch take turns step by step."""', *pad(prologue(m)),
               f"    steps = {self.steps_expr()}", *pad(tickets), f"    for base in H.serial(0, {m.HEADS}, {self.batch}):", *pad(body, 2),
               "    # worker end: every store this worker issued has arrived", *pad(end)]
        wait = ["@H.inline", "def wait_step(st, k):", *pad(["waiting = 1", "spins = 0", "while waiting == 1:", "    if H.atomic_load(st.ctl[GO]) >= k + 1:", "        waiting = 0",
                                                           "    elif H.atomic_load(st.ctl[ABORT]) != 0:", "        waiting = 0", "    elif spins > SPIN_LIMIT:",
                                                           "        H.atomic_store(st.ctl[ABORT], 1)", "        waiting = 0", "    else:", "        spins = spins + 1", "        H.pause()"])]
        ctl = ["# cells of st.ctl: one 128-byte line each (GO by the step master, ARRIVE by the workers)", "GO = 0", "ARRIVE = 32", "ABORT = 64", "SPIN_LIMIT = 50000000", ""]
        main = ["st = H.record(ctl=H.alloc_ddr((96,), \"int32\"))", "H.fill(st.ctl, 0)", SCALES, f"nch = {m.CHUNKS}",
                "H.hmx_run(job_hmx, b, st, nch, GROUP, skip, cancel=st.ctl[ABORT])",
                f"H.work_run(job_hvx, GROUP, b, st, {', '.join(m.TENSORS)}, nch, skip, nodma)", "H.wait_hmx_run()", "H.drain()"]
        return "\n".join(ctl + ["", *hmx, "", "", *wait, "", "", *hvx]) + "\n\n\n", main

    # ---- stepjob form ----
    def stepjob(self):
        """per step: hmx_run(the matrix blocks after the step before) + work_run(the vector blocks of this step) + wait_hmx_run; DMA by the main
        thread: the joins of a step before it, its issues after it (a join earlier and an issue later than in the resident form: still legal)."""
        m, L, G, S = self.m, self.L, self.G, self.S
        kinds = {("pro", s): 1 + i for i, s in enumerate(L.pro)} | {("steady", s): 1 + len(L.pro) + s for s in range(S)}
        for (kind, s), k in kinds.items():                     # a join after an issue of the same instance in one step would read too early here
            acts = L.stage[s, kind]
            for i, a in enumerate(acts):
                if a.kind == "join":
                    assert not any(x.kind == "issue" and x.block == a.block and (x.off, x.fixed) == (a.off, a.fixed) for x in acts[:i]), f"stepjob: {a.block} issued and joined in one step"
        vec = []
        for (kind, s), k in kinds.items():
            calls = [a for a in L.stage[s, kind] if a.kind == "call"]
            body = self.actions(calls, None if kind == "pro" else "chunk")
            if body:
                vec += [f"{'if' if not vec else 'elif'} kind == {k}:", *pad(body)]
        mat = []
        for s in range(S):
            body = []
            for b, o in L.hmx[s]:
                z = "cc" if o == 0 else f"cc + {o}"
                body.append(self.pr.blocks[b]["call"].format(n=f"H.select_scalar({z} >= 0, H.select_scalar({z} < nch, n, 0), 0)", lp=f"({z} + 2) % 2"))
            if body:
                mat += [f"{'if' if not mat else 'elif'} stage == {s}:", *pad(body)]
        job_v = ["@H.worker(nonalias=\"allocations\")", "def job_vector(tid, nworkers, b, kind, g, chunk, n, nch):",
                 '    """the vector blocks of one step (kind: prologue stages, then the stages of the chunk loop)"""', *pad(prologue(m)[:1]),
                 "    lp = chunk % 2", "    np = (chunk + 1) % 2", "    start = chunk * 64", *pad(vec or ["pass"])]
        job_m = ["@H.worker(nonalias=\"allocations\")", "def job_matrix(tid, nworkers, b, stage, g, cc, n, nch):",
                 '    """the matrix blocks after one step: (stage, group, loop chunk) of that step"""', *pad(mat or ["pass"])]
        size = lambda f: (2 * G if f in self.pr.chunk_fetch else G) * m.GROUP
        tickets = [f't_{f} = H.alloc_ticket_array({size(f)}, engine="dma")' for f in self.pr.fetch] + [f't_{d} = H.alloc_ticket_array({G * m.GROUP}, engine="dma")' for d in self.pr.store]

        def dma(acts, c, which):
            sel = [a for a in acts if a.kind in ("join", "issue") and (which == "all" or (a.kind == "join") == (which == "before"))]
            lines = self.actions(sel, c)
            if not lines:
                return []
            lines = [re.sub(r"t_(\w+)\[g \* 2 \+ ([^\]]+)\]", r"t_\1[(g * 2 + \2) * GROUP + tid]", x) for x in lines]
            lines = [re.sub(r"t_(\w+)\[g\]", r"t_\1[g * GROUP + tid]", x) for x in lines]
            return ["for tid in H.serial(GROUP):", *pad(lines)]
        M = [1 if L.hmx[s] else 0 for s in range(S)]

        def step(kind, s, c):
            k = kinds[kind, s]
            first_pro = kind == "pro" and s == L.pro[0]
            if kind == "steady":
                prev = [f"ps = H.select_scalar(g > 0, {s}, {(s - 1) % S})", f"pg = H.select_scalar(g > 0, g - 1, {G - 1})",
                        f"pc = H.select_scalar(g > 0, chunk, {'chunk' if s > 0 else 'chunk - 1'})", f"pm = H.select_scalar(g > 0, {M[s]}, {M[(s - 1) % S]})"]
            elif first_pro:
                prev = [f"ps = {s}", f"pg = g - 1", "pc = -1", f"pm = H.select_scalar(g > 0, {M[s]}, 0)"]
            else:
                prev = [f"ps = H.select_scalar(g > 0, {s}, {s - 1})", f"pg = H.select_scalar(g > 0, g - 1, {G - 1})", "pc = -1", f"pm = H.select_scalar(g > 0, {M[s]}, {M[s - 1]})"]
            prev.append(f"pn = {self.split('count', 'pg')}")
            run = ["if pm == 1:", "    H.hmx_run(job_matrix, b, ps, pg, pc, pn, nch, cancel=ctl[0])",
                   f"H.work_run(job_vector, GROUP, b, {k}, g, {c or -1}, n, nch)", "if pm == 1:", "    H.wait_hmx_run()"]
            acts = L.stage[s, kind]
            return self.group_head() + prev + dma(acts, c, "before") + run + dma(acts, c, "after")
        body = [*self.counts(), "# step 0: start of the batch", f"for g in H.serial({G}):", *pad(self.group_head() + (dma(L.start, None, "all") or ["pass"]))]
        for s in L.pro:
            body += [f"# prologue stage {s} (loop chunk -1)", f"for g in H.serial({G}):", *pad(step("pro", s, None))]
        loop = ["start = chunk * 64", "lp = chunk % 2", "np = (chunk + 1) % 2"]
        for s in range(S):
            loop += [f"# stage {s}", f"for g in H.serial({G}):", *pad(step("steady", s, "chunk"))]
        body += ["for chunk in H.serial(nch):", *pad(loop)]
        if L.tail:
            last = S * G - 1
            body += ["# tail: the matrix blocks after the last step", f"H.hmx_run(job_matrix, b, {S - 1}, {G - 1}, nch - 1, n{G - 1}, nch, cancel=ctl[0])", "H.wait_hmx_run()"]
        end = [f"for g in H.serial({G}):", "    for tid in H.serial(GROUP):", *pad([f"H.wait_dma(t_{d}[g * GROUP + tid])" for d in self.pr.store], 2)]
        main = ["ctl = H.alloc_ddr((32,), \"int32\")", "H.fill(ctl, 0)", SCALES, f"nch = {m.CHUNKS}", *tickets,
                f"for base in H.serial(0, {m.HEADS}, {self.batch}):", *pad(body), *end, "H.drain()"]
        return "\n".join([*job_v, "", "", *job_m]) + "\n\n\n", main

    # ---- the whole file ----
    def kernel(self, title):
        m, pr = self.m, self.pr
        x = m.STEP                                                   # step_blocks.py: everything here comes from the example
        code = ["\n".join([f"GROUP = {m.GROUP}      # heads per group", "ROW = H.layout.row_major()"] + [f"{k} = {v}" for k, v in sorted(x.layouts.items())]), *x.derived, *(x.code[b].rstrip("\n") for b in pr.order)]
        names = [w for w in m.BUFFERS]
        rec = ",\n        ".join(f'{w}=H.alloc_vtcm({re.sub(r"\bG\b", str(self.G), m.BUFFERS[w]["shape"])}, "{m.BUFFERS[w]["dtype"]}")' for w in names)
        lay = "H.annotate_layout({" + ", ".join(f"b.{w}: {m.BUFFERS[w]['layout']}" for w in names) + "})"
        head = [f"H.annotate_layout({{{', '.join(f'{t}: ROW' for t in m.TENSORS)}}})", f"b = H.record(\n        {rec})", lay]
        if self.form == "resident":
            jobs, main = self.resident()
        else:
            jobs, main = self.stepjob()
        args = [f"{t}: H.Tensor" for t in m.TENSORS] + [f"workers={m.GROUP}", f"{x.length}: H.Dynamic(max={m.LENGTH['max']}, multiple_of={x.chunk}) = {m.LENGTH['default']}", "skip=0", "nodma=0"]
        sign = f"@H.prim_func\ndef {m.ENTRY}({', '.join(args)}):\n"
        text = f'"""{title}"""\nfrom tilelang.hexagon import language as H\n\n' + "\n\n\n".join(code) + "\n\n\n" + jobs + sign + "\n".join(pad(head + main)) + "\n"
        ast.parse(text)
        return text


def pick(path, tokens=None, rank=1):
    x = json.loads(Path(path).read_text())
    if "stages" in x:
        return x
    r = next(r for r in x["results"] if r["tokens"] == tokens)
    return r["best"][rank - 1]


def generate(serial, plan, out, title_extra="", arch="v81"):
    pr = P.load(serial, arch)
    g = Gen(pr, plan)
    show = {k: plan[k] for k in ("groups", "form") if k in plan} | dict(stages=[[[*map(str, b)] for b in s.get("vector", [])] + [["M", *map(str, b)] for b in s.get("matrix", [])] for s in plan["stages"]])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(g.kernel(f"Written by tileweave/tw_kernel/steps/generate.py from {Path(serial).name}.  Plan: {json.dumps(show)}.{title_extra}"))
    return g


if __name__ == "__main__":
    a = sys.argv[1:]
    opt = lambda n, d=None: a[a.index(n) + 1] if n in a else d
    plan = pick(a[1], int(opt("--tokens", 0)) or None, int(opt("--rank", 1)))
    if opt("--form"):
        plan = dict(plan, form=opt("--form"))
    generate(a[0], plan, a[2], arch=opt("--arch", "v81"))
    if opt("--tokens"):
        from ring_generate import choice
        choice.check_shape(a[0], opt("--arch", "v81"), {P.length(a[0]): int(opt("--tokens"))})
    print("OK", a[2])
