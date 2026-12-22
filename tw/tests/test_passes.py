"""Host-only checks of the passes (standard library; run: python3 -m tw.tests.test_passes)."""
import json
import tempfile
from pathlib import Path

from tw import build, deps as deps_pass, params as params_pass, parse as parse_pass, schedule as schedule_pass, storage

ROOT = Path(__file__).resolve().parents[1]


def run(name, **changes):
    config = json.loads((ROOT / "configs" / f"{name}.json").read_text())
    config.update(changes)
    out = Path(tempfile.mkdtemp())
    build.generate(ROOT / "examples_v1" / f"{name}.py", config, out)
    return {p.stem: (json.loads(p.read_text()) if p.suffix == ".json" else p.read_text()) for p in out.iterdir()}


def slots(result):
    return {b["name"]: b["slots"] for b in result["storage"]["buffers"]}


def test_stage1_text_is_stable():
    # stage 1 text (results/stage1-gemm-prefill/base/kernel.py) up to the E15 refinement of 2026-12-09
    # (the first W prefetch no longer moves above prepare_activation, whose worker submits transfers);
    # the current text is the regression baseline
    reference = ROOT / "tests/baseline/gemm_prefill.py"
    assert run("gemm_prefill")["kernel"] == reference.read_text()


def test_capacity_matches_compiler_bound():
    assert run("gemm_prefill")["storage"]["vtcm_bytes"] == 7499770     # lowering-manifest conservative vtcm


def test_slots_follow_lifetimes():
    assert slots(run("gemm_prefill")) == dict(staging=1, A=1, raw=1, B=2, C=2)
    assert slots(run("gemm_prefill_packed"))["B"] == 3                 # distance 2 + one instance in flight
    assert slots(run("gemm_pack_weight")) == dict(raw=2, packed=2)


def test_carried_dependencies():
    r = run("fa_prefill")
    forms = {(c["block"], c["buffer"]): c["form"] for c in r["deps"]["carried"]}
    assert forms[("matmul:O", "O")] == "ring"                          # O = matmul(..., prefix=(d, O))
    assert forms[("softmax_worker", "m")] == "inplace" and forms[("softmax_worker", "l")] == "inplace"
    assert slots(r)["O"] == 2 and slots(r)["m"] == 1                   # ping-pong derived, state in place
    order = r["schedule"]["kb"]["simulated_order"]
    # the product that reads the previous O waits for it before it is submitted
    assert order.index("wait matmul:O[0]") < order.index("submit matmul:O[1]")
    # in-place state: softmax instances run in serial order
    runs = [x for x in order if x.startswith("run softmax_worker")]
    assert runs == sorted(runs)


def test_no_overlap_when_depth_is_zero():
    config = json.loads((ROOT / "configs/gemm_prefill.json").read_text())
    config["tiles"]["chunk"]["overlap"] = 0
    out = Path(tempfile.mkdtemp())
    build.generate(ROOT / "examples_v1/gemm_prefill.py", config, out)
    storage_report = json.loads((out / "storage.json").read_text())
    assert {b["name"]: b["slots"] for b in storage_report["buffers"]}["C"] == 1


def test_too_few_slots_is_detected():
    prog = parse_pass.parse(ROOT / "examples_v1/gemm_prefill.py")
    config = json.loads((ROOT / "configs/gemm_prefill.json").read_text())
    tensors = {k: {"dtype": v} for k, v in config["tensors"].items()}
    deps = deps_pass.analyze(prog, "workers", tensors)
    params = params_pass.Params(prog, config)
    sched = schedule_pass.schedule(prog, deps, params)["chunk"]
    # move the store before the wait of its product: the 6.1 check must reject it
    events = sched.events
    wait = next(i for i, e in enumerate(events) if e.op == "wait" and e.item.name == "matmul:C")
    events[wait], events[wait + 1] = events[wait + 1], events[wait]
    try:
        storage.plan_loop(sched, deps)
    except storage.StorageError:
        return
    raise AssertionError("a read before the writer completed was not detected")


def _body(*rows, data_only=False):
    """A hand-built loop body: (name, kind, reads, writes) over ring buffers, scheduled with the pass's dependency view."""
    from types import SimpleNamespace as NS
    from tw.ir import KINDS, Buffer, Inst, Loop
    loop = Loop("c", "n")
    deps = deps_pass.Deps()
    seen = []
    for name, kind, reads, writes in rows:
        inst = Inst(name, KINDS[kind], None, [], {}, [name], loop, 0)
        inst.reads, inst.writes = [(r, None) for r in reads], [(w, None) for w in writes]
        for n in reads + writes:
            deps.buffers.setdefault(n, Buffer(n, None, "float16", "ROW", [], None, declared=True, axes={0: ("ring", "c")}))
        for x in seen:
            wrote, used = {n for n, _ in x.writes}, {n for n, _ in x.reads + x.writes}
            for n in wrote & set(reads) - ({n for n, _ in x.reads} if data_only else set()):
                deps.edges.append((x, inst, n, False))              # data: x wrote what inst reads
            for n in (set() if data_only else used & set(writes)):
                deps.edges.append((x, inst, n, False))              # order: inst rewrites what x used
        seen.append(inst)
        loop.items.append(inst)
    params = NS(config={}, prefetch={}, overlap=lambda l: 1, drain=lambda i: 1)
    return schedule_pass.schedule_loop(loop, deps, params)


def test_late_placement_respects_rewrites():
    # v is read only by the later product O -> S10 moves prep_v next to that submit ...
    rows = [("prep_k", "vector", ["kraw"], ["k"]), ("prep_v", "vector", ["vraw", "st"], ["v"]),
            ("S", "matrix", ["k"], ["s"]), ("soft", "vector", ["s"], ["p"]), ("O", "matrix", ["p", "v"], ["o"])]
    notes = _body(*rows).notes
    assert any(n.startswith("S10 prep_v: read only by") for n in notes)
    # ... but not when a block in between rewrites the state prep_v reads
    rows[3] = ("soft", "vector", ["s"], ["p", "st"])
    sched = _body(*rows)
    assert not any(n.startswith("S10 prep_v: read only by") for n in sched.notes)
    names = [e.item.name for e in sched.events if e.op == "run"]
    assert names.index("prep_v") < names.index("soft")
    # the same case seen with value-style dependencies (an in-place update is not an edge): the S10 guard itself refuses
    rows[3] = ("soft", "vector", ["s", "st"], ["p", "st"])
    sched = _body(*rows, data_only=True)
    assert any(n.startswith("S10 prep_v: not moved") for n in sched.notes), sched.notes


def test_first_prefetch_is_not_moved_over_a_user_of_its_buffer():
    from types import SimpleNamespace as NS
    from tw.emit import prologue_position
    from tw.ir import Loop
    item = lambda name, reads=(), writes=(): NS(name=name, reads=[(r, None) for r in reads], writes=[(w, None) for w in writes])
    events = [NS(item=item("let:rows"), op="run"), NS(item=item("prep", ["x"], ["a"]), op="run"),
              NS(item=item("scan", ["ring"], ["t"]), op="run"), NS(item=item("post", ["a"], ["u"]), op="run"),
              NS(item=Loop("c", "n"), op="run")]
    # the prefetch writes `ring`: it may pass `post` but not `scan`, which still reads the old content
    assert prologue_position(events, 4, "ring[initial] = fetch(W[initial])", {"ring"}) == 3
    # without that conflict it moves up to the scalar it uses
    assert prologue_position(events, 4, "other[initial] = fetch(W[rows])", {"other"}) == 1


def test_first_prefetch_is_not_moved_over_a_dispatch_that_drains_transfers():
    import ast
    from types import SimpleNamespace as NS
    from tw.emit import prologue_position
    from tw.ir import KINDS, Loop
    fn = lambda src: ast.parse(src).body[0]
    functions = {"helper": fn("def helper(t):\n    r = H.dma_submit(dst=t, src=t)\n")}
    block = lambda name, src: NS(name=name, reads=[], writes=[], kind=KINDS["vector"], callee=NS(node=fn(src)))
    plain = block("plain", "def plain(tid, n, a):\n    H.fill(a, 0)\n")
    direct = block("direct", "def direct(tid, n, a):\n    r = H.dma_submit(dst=a, src=a)\n")
    nested = block("nested", "def nested(tid, n, a):\n    helper(a)\n")
    for worker, expected in ((plain, 0), (direct, 1), (nested, 1)):
        events = [NS(item=worker, op="run"), NS(item=Loop("c", "n"), op="run")]
        # the entry drains its own transfers before dispatching a worker that submits transfers
        assert prologue_position(events, 1, "ring[i] = fetch(W[i])", {"ring"}, functions) == expected
    events = [NS(item=direct, op="run"), NS(item=Loop("c", "n"), op="run")]
    assert prologue_position(events, 1, "ring[i] = fetch(W[i])", {"ring"}) == 0   # without the function table: old behaviour


def _table_kernel(body, blocks="", table='x=TW.buf("float32", ROW, (c.slots, hb.lanes, 64)), y=TW.buf("float32", ROW, (hb.lanes, 64))'):
    source = f'''
from tilelang.hexagon import language as H
from tw import language as TW
ROW = H.layout.row_major()

@TW.block(reads=("x",), writes=("y",))
def use(tid, nworkers, b, slot):
    H.store_vector(b.y[tid, :64], H.load_vector(b.x[slot, tid, :64]))
{blocks}
@TW.kernel
def k(T: H.Tensor, U: H.Tensor, n=640):
    b = TW.record({table})
    for hb in TW.tiles(12, lanes=True):
        for c in TW.tiles(n, exact=True):
{body}
'''
    out = Path(tempfile.mkdtemp())
    (out / "in.py").write_text(source)
    config = dict(workers=dict(name="workers", value=6), tiles=dict(hb=dict(size=6), c=dict(size=64)))
    build.generate(out / "in.py", config, out)
    result = {p.stem: (json.loads(p.read_text()) if p.suffix == ".json" else p.read_text()) for p in out.iterdir() if p.suffix in (".json", ".py")}
    result["kernel"] = (out / "kernel.py").read_text()
    return result


FETCH_USE = "            TW.fetch(b.x[c.slot, TW.lane], T[c.start:c.start + 64, hb + TW.lane])\n            use(b, c.slot)\n"


def _rejected(*args, **kwargs):
    try:
        _table_kernel(*args, **kwargs)
    except ValueError as error:
        return str(error)
    raise AssertionError("accepted")


def test_declared_ring_and_lanes_are_derived():
    r = _table_kernel(FETCH_USE)
    shapes = {b["name"]: b["shape"] for b in r["storage"]["buffers"]}
    assert shapes == {"b.x": [1, 6, 64], "b.y": [6, 64]}, shapes           # late prefetch reuses the slot just read
    # the author's larger ring is used: the next prefetch moves up to the wait (S15) and needs both slots
    r = _table_kernel(FETCH_USE, table='x=TW.buf("float32", ROW, (2, hb.lanes, 64)), y=TW.buf("float32", ROW, (6, 64))')
    assert any(n.startswith("S15 fetch:x") for n in r["schedule"]["c"]["rules_fired"])
    assert any("P7 ring of loop c: 2" in n for n in r["schedule"]["c"]["rules_fired"])


def test_declared_axes_too_small_are_rejected():
    assert "lanes" in _rejected(FETCH_USE, table='x=TW.buf("float32", ROW, (c.slots, 4, 64)), y=TW.buf("float32", ROW, (6, 64))')
    assert "lanes" in _rejected(FETCH_USE, table='x=TW.buf("float32", ROW, (c.slots, hb.lanes, 64)), y=TW.buf("float32", ROW, (5, 64))')


def test_declared_direction_is_checked():
    wrong = '''
@TW.block(reads=("x", "y"))
def bad(tid, nworkers, b, slot):
    H.store_vector(b.y[tid, :64], H.load_vector(b.x[slot, tid, :64]))
'''
    assert "declared as read only" in _rejected(FETCH_USE + "            bad(b, c.slot)\n", blocks=wrong)
    wrong = '''
@TW.block(reads=("y",), writes=("x",))
def bad(tid, nworkers, b, slot):
    v = H.load_vector(b.x[slot, tid, :64]) + H.load_vector(b.y[tid, :64])
'''
    assert "the body only reads them" in _rejected(FETCH_USE + "            bad(b, c.slot)\n", blocks=wrong)
    assert "not a field" in _rejected(FETCH_USE, blocks="", table='x=TW.buf("float32", ROW, (c.slots, hb.lanes, 64)), z=TW.buf("float32", ROW, (6, 64))')


def test_inspected_field_is_not_overtaken():
    blocks = '''
@TW.block(reads=("y",), writes=("z",))
def look(tid, nworkers, b):
    H.trace_buffer(7, b.w[tid])
    H.store_vector(b.z[tid, :64], H.load_vector(b.y[tid, :64]))
'''
    table = ", ".join(f'{n}=TW.buf("float32", ROW, ({d}))' for n, d in (("x", "c.slots, hb.lanes, 64"), ("y", "hb.lanes, 64"), ("z", "hb.lanes, 64"), ("w", "hb.lanes, 64")))
    body = FETCH_USE + "            look(b)\n            TW.store(U[c.start:c.start + 64, hb + TW.lane], b.z[TW.lane])\n" \
        "            TW.fetch(b.w[TW.lane], T[c.start:c.start + 64, hb + TW.lane])\n"
    steady = [(e["op"], e["block"]) for e in _table_kernel(body, blocks=blocks, table=table)["schedule"]["c"]["steady_state"]]
    assert steady.index(("run", "look")) < steady.index(("submit", "fetch:w")), steady


def test_stream_block_needs_a_protocol():
    blocks = '''
@TW.block(writes=("y",), engine="hmx_thread")
def stream(tid, nworkers, b):
    H.fill(b.y, 0.0)
'''
    assert "protocol" in _rejected("            stream(b)\n" + FETCH_USE.replace("use(b, c.slot)", "use(b, c.slot)"), blocks=blocks)


def variant(name, edits=(), off=(), **changes):
    """Generate from an example with text edits [(old, new)], rules switched off and configuration changes."""
    text = (ROOT / "examples_v1" / f"{name}.py").read_text()
    for old, new in edits:
        assert old in text, old
        text = text.replace(old, new)
    config = json.loads((ROOT / "configs" / f"{name}.json").read_text())
    for key, value in changes.items():
        node = config
        *path, last = key.split("__")
        for part in path:
            node = node.setdefault(part, {})
        node[last] = value
    if off:
        config["off"] = list(off)
    out = Path(tempfile.mkdtemp())
    (out / f"{name}.py").write_text(text)
    build.generate(out / f"{name}.py", config, out)
    result = {p.stem: (json.loads(p.read_text()) if p.suffix == ".json" else p.read_text()) for p in out.iterdir() if p.suffix in (".json", ".py")}
    result["kernel"] = (out / "kernel.py").read_text()
    result["fired"] = set(result["rules"]["fired"])
    return result


def refused(*args, **kwargs):
    try:
        variant(*args, **kwargs)
    except ValueError as error:
        return str(error)
    raise AssertionError("accepted")


def test_tail_call_sites_and_zero_fill():
    r = variant("fa_prefill")
    entry = r["kernel"].split("def fa_prefill")[1]
    # E19: the delayed split-tail block is the loop's current instance; its call sites appear once (4 = 2 x 2 tiles)
    assert "E19" in r["fired"] and entry.count("H.work_run(softmax_worker") == 4
    # E20: valid length over the loop index itself
    assert "E20" in r["fired"] and "kb_valid = H.min(BC, seq - kb * BC)" in entry
    # E11b + E11c: one fill per q block, rows the product reads only; none before the calls
    assert {"E11b", "E11c"} <= r["fired"] and "H.fill(P[P_slot, :rows, :], 0)" in entry and entry.count("H.fill(P[") == 1
    # E19 off: softmax is delayed in the loop, E6b drops the impossible short site there (2 in the loop + 4 after it)
    r = variant("fa_prefill", off=["E19"])
    assert "E6b" in r["fired"] and "E19" not in r["fired"] and r["kernel"].count("H.work_run(softmax_worker") == 6
    # no delay (overlap 0): neither rule has anything to do
    r = variant("fa_prefill", tiles__kb__overlap=0)
    assert not {"E19", "E6b"} & r["fired"]
    # the fill is needed for the block's own loop axis: not hoisted (E11b), filled before the short call
    r = variant("fa_prefill", [('pad_tail=("probabilities@rows",)', 'pad_tail=("probabilities@kv_rows",)')])
    assert "E11b" not in r["fired"] or "for P_slot" not in r["kernel"]
    assert "H.fill(P[slot, :rows, :], 0)" in r["kernel"]
    # a reader without a stated valid_m: the whole plane is filled (E11c does not apply to P)
    r = variant("fa_prefill", [("O = TW.matmul(P, v, prefix=(d, O), valid_m=rows, ", "O = TW.matmul(P, v, prefix=(d, O), ")])
    assert "H.fill(P[P_slot, :, :], 0)" in r["kernel"]
    # E20 only where a split-tail block is in the body
    assert "E20" not in variant("gemm_prefill")["fired"]


def test_outer_loop_overlap():
    assert "S17" in variant("fa_prefill")["fired"]
    assert "S17" not in variant("fa_prefill", tiles__qb__overlap=0)["fired"]
    assert "not supported" in refused("fa_prefill", tiles__qb__overlap=1)


def test_step_pipeline():
    r = variant("mamba2_prefill")
    entry = r["kernel"].split("def mamba2_prefill")[1]
    assert {"S4", "S16", "E17", "F1", "F1b", "P7"} <= r["fired"]
    # E17: one loop with a run-time lag; F1: one fused dispatch
    assert entry.count("for st in H.serial") == 1 and "st_lag = 2" in entry and entry.count("H.work_run(stage_b__stage_a") == 1
    # F1b: the transfer of the second part is submitted before the first part runs
    worker = r["kernel"].split("def stage_b__stage_a")[1].split("@H.prim_func")[0]
    assert worker.index("stage_a_submit(") < worker.index("stage_b(") < worker.index("stage_a_finish(")
    # E17 off: two loops under the run-time condition
    r = variant("mamba2_prefill", off=["E17"])
    assert r["kernel"].split("def mamba2_prefill")[1].count("for st in H.serial") == 2 and "E17" not in r["fired"]
    # state not lane-private: S16 forbids the delay, nothing is conditional, nothing is fused
    r = variant("mamba2_prefill", [('"state@lanes"', '"state"')])
    assert not {"E17", "F1", "F1b"} & r["fired"] and "st_lag" not in r["kernel"]
    assert any(n.startswith("S16 stage_b: not delayed") for n in r["schedule"]["st"]["rules_fired"])
    # the earlier part is passed the tensor the transfer reads: the submit stays where it is
    r = variant("mamba2_prefill", [("stage_b(b, y, st.slot", "stage_b(b, x, st.slot")])
    assert "F1" in r["fired"] and "F1b" not in r["fired"] and "stage_a_submit" not in r["kernel"]


def test_lane_declarations_are_checked():
    ok = {a["subject"]: a["status"] for a in variant("mamba2_prefill")["assumptions"]}
    assert ok["stage_a: state@lanes"] == ok["stage_b: state@lanes"] == "verified"
    assert ok["s32: first axis indexed by tid in job_final, job_init, job_prep"] == "verified"
    # a worker body that touches the neighbouring lane
    assert "not st.start + tid" in refused("mamba2_prefill", [("H.store_vector(b.state[hl, nn, 32 * pt:32 * pt + 32],",
                                                             "H.store_vector(b.state[hl + 1, nn, 32 * pt:32 * pt + 32],")])
    # a per-thread axis shorter than the worker count
    assert "smaller than the worker count" in refused("mamba2_prefill", [("JOBS = 6", "JOBS = 4")])
    # a stream protocol is never verifiable: listed
    listed = [a for a in variant("dsa_indexer")["assumptions"] if a["id"] == "A3"]
    assert len(listed) == 2 and all(a["status"] == "unverified" for a in listed)


def test_task_group():
    r = variant("kda_prefill")
    entry = r["kernel"].split("def kda_prefill")[1]
    assert {"F2", "T1", "E16", "E18"} <= r["fired"]
    assert "if 2 * hb_valid <= hb_size:" in entry and "phase_a_split" in entry and "while hb < heads:" in entry
    assert entry.count("H.profile_mark(") == 13
    status = {a["id"]: a["status"] for a in r["assumptions"]}
    assert status["A6"] == status["A7"] == "verified"
    # a static lane tile size: a plain stepped loop, not a while loop
    r = variant("kda_prefill", tiles__hb__size=6)
    assert "E16" not in r["fired"] and "while hb" not in r["kernel"]
    # the block and the group are not adjacent: no fused dispatch, the split worker stays
    r = variant("kda_prefill", [("            with TW.tasks(", "            gap = c.start + 1\n            with TW.tasks(")])
    assert "F2" not in r["fired"] and "T1" in r["fired"]
    # no marks unless asked for
    r = variant("kda_prefill", [('@TW.kernel(marks="phase_marks")', "@TW.kernel")])
    assert "E18" not in r["fired"] and "profile_mark" not in r["kernel"].split("def kda_prefill")[1]


TASKS = """
@H.inline
def one(src, scr, b):
    H.store_vector(b.t[scr, :64], H.load_vector(b.x[0, src, :64]))
    H.store_vector(b.y[src, 0:32], H.load_vector(b.t[scr, 0:32]))

@H.inline
def two(src, scr, b, lo):
    H.store_vector(b.y[src, lo:lo + 32], H.load_vector(b.x[0, src, 0:32]))
"""
TASK_TABLE = ", ".join(f'{n}=TW.buf("float32", ROW, ({d}))' for n, d in (("x", "c.slots, hb.lanes, 64"), ("y", "hb.lanes, 64"), ("t", "hb.lanes, 64")))


def _task_kernel(calls):
    body = "            TW.fetch(b.x[c.slot, TW.lane], T[c.start:c.start + 64, hb + TW.lane])\n" \
        '            with TW.tasks("g", reads=("x",), writes=("y", "t")):\n' + "".join(f"                {c}\n" for c in calls)
    return _table_kernel(body, blocks=TASKS, table=TASK_TABLE)


def test_tasks_split_and_independence():
    r = _task_kernel(["one(TW.lane, TW.scratch, b)", "two(TW.lane, TW.scratch, b, 32)"])
    status = {a["id"]: a["status"] for a in r["assumptions"]}
    assert "T1" in r["rules"]["fired"] and "g_split" in r["kernel"] and status["A6"] == "verified" and status["A7"] == "verified"
    # one task: nothing to split
    r = _task_kernel(["one(TW.lane, TW.scratch, b)"])
    assert "T1" not in r["rules"]["fired"] and "g_split" not in r["kernel"]
    # two tasks writing the same region: not provably independent, listed
    r = _task_kernel(["one(TW.lane, TW.scratch, b)", "two(TW.lane, TW.scratch, b, 0)"])
    listed = [a for a in r["assumptions"] if a["id"] == "A6"]
    assert listed[0]["status"] == "unverified" and "y" in listed[0]["detail"] and "without splitting" in listed[0]["detail"]
    # ... and then no thread is given another lane's task: no split worker, the plain dispatch only
    assert "g_split" not in r["kernel"] and "T1" not in r["rules"]["fired"] and "H.work_run(g," in r["kernel"].replace("g_tasks", "g")


def test_queue_rules_and_descriptors():
    r = variant("gdn_prefill")
    assert {"S11", "S12", "S15", "E7c", "P7"} <= r["fired"]
    # switched off one at a time, each leaves its own trace: more waits (S11, S12), a later prefetch (S15)
    waits = lambda x: x["kernel"].split("def gdn_prefill")[1].count("H.wait_")
    assert waits(variant("gdn_prefill", off=["S11"])) > waits(r) and waits(variant("gdn_prefill", off=["S12"])) > waits(r)
    order = [(e["op"], e["block"]) for e in variant("gdn_prefill", off=["S15"])["schedule"]["c"]["steady_state"]]
    assert order.index(("submit", "fetch:ready")) > order.index(("run", "phase1a"))
    # a kernel whose transfers are whole rows and whose products never read one another: none of them fires
    plain = set(_table_kernel(FETCH_USE)["rules"]["fired"])
    assert not {"S11", "S12", "E7c"} & plain
    # S5 / S10 need a product that reads its own previous instance / a sync block read only by a later group
    assert {"S5", "S10"} <= variant("fa_prefill")["fired"] and not {"S5", "S10"} & variant("gemm_prefill")["fired"]



# ---- inputs written for the tests only (tw/tests/inputs): none of them is one of the kernels ----
def toy(name, edits=(), off=(), **changes):
    """Generate from tests/inputs/<name>.py with text edits, rules switched off and configuration changes."""
    text = (ROOT / "tests" / "inputs" / f"{name}.py").read_text()
    for old, new in edits:
        assert old in text, old
        text = text.replace(old, new)
    config = json.loads((ROOT / "tests" / "inputs" / f"{name}.json").read_text())
    for key, value in changes.items():
        node = config
        *path, last = key.split("__")
        for part in path:
            node = node.setdefault(part, {})
        if value is None:
            node.pop(last, None)
        else:
            node[last] = value
    if off:
        config["off"] = list(off)
    out = Path(tempfile.mkdtemp())
    (out / f"{name}.py").write_text(text)
    build.generate(out / f"{name}.py", config, out)
    result = {p.stem: (json.loads(p.read_text()) if p.suffix == ".json" else p.read_text()) for p in out.iterdir() if p.suffix in (".json", ".py")}
    result["kernel"] = (out / "kernel.py").read_text()
    result["entry"] = result["kernel"].split(f"def {name}(")[1]
    result["fired"] = set(result["rules"]["fired"])
    result["notes"] = [n for s in result["schedule"].values() for n in s.get("rules_fired", [])]
    return result


def toy_refused(*args, **kwargs):
    try:
        toy(*args, **kwargs)
    except ValueError as error:
        return str(error)
    raise AssertionError("accepted")


def test_toy_carried_product_and_tails():
    """blend: a product carried through its prefix, split tails, zero fill (value form, one tile loop in another)."""
    r = toy("blend")
    e = r["entry"]
    assert {"D5", "S5", "S10", "E6", "E7b", "E11", "E11b", "E11c", "E13", "E19", "E20"} <= r["fired"]
    # D5: acc is one state plus one producer per iteration -> a carried edge, two instances, the previous one as prefix
    assert {"block": "matmul:acc", "buffer": "acc", "form": "ring"} in r["deps"]["carried"]
    assert slots(r)["acc"] == 2 and "prefix=(sc[slot, :, :, :], acc[slot_back1, :, :])" in e
    assert "D5" not in toy("chain")["fired"]
    # S5: the product reads its previous instance on the same engine: its ticket is waited once per iteration, before the
    # block that rewrites what it reads, never between two submits
    assert any(n.startswith("S5 matmul:acc") for n in r["notes"]) and e.count("H.wait_hmx(acc_ticket") == 2
    # S10: pack_cols is read only by the delayed product: it runs just before that submit (after weigh), not where it is written
    assert any(n.startswith("S10 pack_cols") for n in r["notes"])
    order = lambda x: [(s["op"], s["block"]) for s in x["schedule"]["cb"]["steady_state"]]
    assert order(r).index(("run", "weigh")) < order(r).index(("run", "pack_cols")) < order(r).index(("submit", "matmul:acc"))
    late = toy("blend", off=["S10"])
    assert "S10" not in late["fired"] and order(late).index(("run", "pack_cols")) < order(late).index(("run", "weigh"))
    # E7b: the transfer descriptor of a row slice follows from the configured shape (rows of 64 two-byte elements)
    assert "src=L[rb:rb + rb_valid, :], rows=rb_valid, row_elements=64, src_offset=(rb * 64) * 2, dst_offset=0, src_stride=64 * 2, dst_stride=64 * 2" in e
    plain = toy("blend", tensors__L="float16")
    assert "l_raw_ticket = H.dma_submit(l_raw[:rb_valid, :], L[rb:rb + rb_valid, :])" in plain["entry"]       # no shape, no descriptor
    # E13: tile counts and strides of a product over generated layouts
    assert "m_tiles=H.ceildiv(rows, 32), n_tiles=H.ceildiv(H.min(BC, n - 0), 32)" in e and "E13" not in toy("chain")["fired"]
    # E6: two call sites per position for a split-tail block, one without the declaration
    assert e.count("H.work_run(pack_right") == 4
    one = toy("blend", [('shape=lambda r_raw: r_raw.shape)}, tail="split")', "shape=lambda r_raw: r_raw.shape)})")])
    assert one["entry"].count("H.work_run(pack_right") == 2
    assert "E6" not in toy("blend", off=["E6"])["fired"]
    # E11: the short call of pack_left is preceded by the fill of its output; no pad_tail, no fill
    assert "        else:\n            H.fill(lt[:rows, :], 0)\n            H.work_run(pack_left, workers, l_raw, lt, rb_valid, lt_layout)" in e
    assert "H.fill(lt[" not in toy("blend", [(', pad_tail=("lt",)', "")])["entry"]
    # E11b: the fill behind the outer tile is hoisted out of the inner loop, once per slot; E11c: only the rows the product reads
    assert "        if rb_valid < BR:\n            for wt_slot in H.serial(2):\n                H.fill(wt[wt_slot, :rows, :], 0)" in e and e.count("H.fill(wt[") == 1
    inner = toy("blend", off=["E11b"])
    assert "E11b" not in inner["fired"] and "for wt_slot" not in inner["entry"] and "H.fill(wt[slot" in inner["entry"]
    whole = toy("blend", off=["E11c"])
    assert "E11c" not in whole["fired"] and "H.fill(wt[wt_slot, :, :], 0)" in whole["entry"]
    bare = toy("blend", [(', pad_tail=("wt@rows",)', "")])
    assert "E11b" not in bare["fired"] and "H.fill(wt[" not in bare["entry"]
    # a reader without a stated valid_m may read every row: the whole plane is filled
    assert "H.fill(lt, 0)" in toy("blend", [("valid_m=rows, valid_n=cb.valid, valid_k=64)", "valid_n=cb.valid, valid_k=64)")])["entry"]
    # E19: the delayed split-tail block is the current instance of the loop: 2 x 2 sites, none repeated after the loop
    assert e.count("H.work_run(weigh") == 4 and "if cb + 1 < cbs:" in e
    old = toy("blend", off=["E19"])
    assert "E6b" in old["fired"] and old["entry"].count("H.work_run(weigh") > 4
    # E20: the valid length is written over the loop index
    assert "cb_valid = H.min(BC, n - cb * BC)" in e
    assert "cb_valid = H.min(BC, n - cb * BC)" not in toy("blend", off=["E20"])["entry"]



def test_toy_slot_binding_and_outer_loop():
    # E3: with slots passed as parameters, the slot formal follows the last buffer formal and the whole buffers are passed
    r = toy("blend", binding=None)
    assert "E3" in r["fired"] and "def pack_right(tid, nworkers, r_raw, rt, slot, n, layout):" in r["kernel"]
    assert "H.work_run(pack_right, workers, r_raw, rt, 0, BC, rt_layout)" in r["entry"]
    assert "E3" not in toy("blend")["fired"] and "def pack_right(tid, nworkers, r_raw, rt, n, layout):" in toy("blend")["kernel"]
    # S17: a product at the level of the outer loop would delay its reader by one outer tile; by default it is not
    final = [("        emit_rows(acc[:rb.valid, :], res[rb, :], rb.valid)",
              "        fin = TW.matmul(prefix=(sc, acc), shape=(rmax, 64), out_layout=TW.tile_layout(order=\"row\", padded=True), "
              "valid_m=rows, valid_n=64, valid_k=0)\n        emit_rows(fin[:rb.valid, :], res[rb, :], rb.valid)")]
    r = toy("blend", final)
    assert "S17" in r["fired"] and any(n.startswith("S17- emit_rows: not delayed") for n in r["notes"])
    assert "S17" not in toy("blend")["fired"]                               # nothing in the outer loop could be delayed
    assert "S17" not in toy("blend", final, tiles__rb__overlap=0)["fired"]  # the configuration decides
    assert "not supported" in toy_refused("blend", final, tiles__rb__overlap=1)


def _slots_in_flight(kernel, entry="relay", var="st"):
    """Executes the generated step loop of `entry` with stand-ins for the H calls and returns the
    (period, steps, iteration, slot) of every fused dispatch that is passed a ring slot whose batch is submitted
    and not yet waited for.  The slot arguments are the ones written `<name> % 2` in the generated call."""
    import ast
    import re
    fn = next(n for n in ast.parse(kernel).body if isinstance(n, ast.FunctionDef) and n.name == entry)
    parent = next(n for n in ast.walk(fn) if isinstance(n, ast.For) and any(isinstance(c, ast.For) and getattr(c.target, "id", "") == var for c in n.body))
    at = next(i for i, c in enumerate(parent.body) if isinstance(c, ast.For) and getattr(c.target, "id", "") == var)
    loop = parent.body[at]
    setup = [c for c in parent.body[:at] if f"{var}_lag" in ast.unparse(c)]
    assert setup and f"{var}_lag" in ast.unparse(loop.iter), "the loop is not the run-time-lag form"
    hits = []

    class Thing:                       # a buffer, a record field, a slice: remembers its first index
        def __init__(self, first=None):
            self.first = first

        def __getattr__(self, name):
            return Thing()

        def __getitem__(self, index):
            return Thing(index[0] if isinstance(index, tuple) else index)

    class Batch:
        def __enter__(self):
            return self

        def __exit__(self, *error):
            return False

    for period in (1, 2, 3):
        for steps in range(1, 7):
            flying = set()

            class H:
                min, max, serial = staticmethod(min), staticmethod(max), staticmethod(lambda *a: range(*a))
                hmx_batch = staticmethod(Batch)

                @staticmethod
                def hmx_submit(dst, **_):
                    flying.add(dst.first)
                    return dst.first

                @staticmethod
                def wait_hmx(slot):
                    flying.discard(slot)
            env = {"H": H, "workers": 6, "nb": 6 * period, f"{var}_period": period, f"{var}s": steps * period, "mul_ticket": {},
                   **{name: Thing() for name in ("b", "src", "dst", "gr", "coef")}}
            for c in setup:
                exec(compile(ast.Module([c], []), "setup", "exec"), env)
            assert env[f"{var}_lag"] == (2 if period > 1 else 1)
            first, last, step = (eval(ast.unparse(a), env) for a in (loop.iter.args + [ast.Constant(1)])[:3])
            for i in range(first, last, step):
                env[var] = i
                for c in loop.body:
                    call = c.value if isinstance(c, ast.Expr) and isinstance(c.value, ast.Call) else None
                    if call is not None and ast.unparse(call.func) == "H.work_run":
                        named = {eval(ast.unparse(a), env) for a in call.args if re.fullmatch(r"\w+ % 2", ast.unparse(a))}
                        assert named, "no slot argument found in the dispatch"
                        hits += [(period, steps, i, slot) for slot in sorted(named & flying)]
                    else:
                        exec(compile(ast.Module([c], []), "body", "exec"), env)
            assert not flying, "a batch was never waited for"
    return hits

def test_toy_step_pipeline():
    """relay: a step loop over lane tiles with one product batch per step (table form)."""
    r = toy("relay")
    e = r["entry"]
    assert {"S13", "S16", "E17", "E17b", "F1", "F1b", "P7"} <= r["fired"]
    # S13: the same submit over a plain index is one asynchronous item: one ticket, one wait after the loop
    assert "        for wg in H.serial(4):\n            gain_ticket = H.hmx_submit(dst=b.gain[wg], lhs=b.ga[wg], rhs=b.gb[wg], mma_mode='shallow')" in e
    assert e.count("H.wait_hmx(gain_ticket)") == 1 and any(row["block"].endswith("gain") for row in r["schedule"]["gr"]["steady_state"] if row["op"] == "wait")
    # S16 + E17: the delay of fold is legal only when the lanes of two neighbouring steps differ: a run-time lag
    assert any(n.startswith("S16 fold") for n in r["notes"])
    assert "        st_lag = 1\n        if st_period > 1:\n            st_lag = 2\n        for st in H.serial(0, sts + st_lag):" in e
    two = toy("relay", off=["E17"])
    assert "E17" not in two["fired"] and two["entry"].count("for st in H.serial") == 2
    # the field is not declared lane-private: the delay is refused, nothing is conditional or fused
    shared = toy("relay", [('"total@lanes"', '"total"')])
    assert not {"E17", "E17b", "F1", "F1b"} & shared["fired"] and "st_lag" not in shared["kernel"]
    # F1: one dispatch for the end of one step and the start of the next; F1b: the transfer of the second part first
    assert e.count("H.work_run(fold__feed") == 1 and "H.work_run(feed," not in e
    worker = r["kernel"].split("def fold__feed")[1].split("@H.prim_func")[0]
    assert worker.index("feed_submit(") < worker.index("fold(") < worker.index("feed_finish(")
    apart = toy("relay", off=["F1"])
    assert "F1" not in apart["fired"] and "fold__feed" not in apart["kernel"]
    kept = toy("relay", [("fold(b, dst, st.slot", "fold(b, src, st.slot")])        # the earlier part is passed the tensor the transfer reads
    assert "F1" in kept["fired"] and "F1b" not in kept["fired"] and "feed_submit" not in kept["kernel"]
    # E17b: the part that is off takes the instance of the part that is on
    assert "            if st < st_lag:\n                st_back1 = H.min(st, sts - 1)\n            if st >= sts:\n                st_cur = H.max(st - st_lag, 0)" in e
    clamped = toy("relay", off=["E17b"])
    assert "E17b" not in clamped["fired"] and "if st < st_lag:" not in clamped["entry"]
    # run the generated loop text itself (index arithmetic only): no dispatch names a slot whose products are in flight,
    # for a lag of 1 (period 1) and of 2 (period 2, 3); the clamped indices (E17b off) do
    assert _slots_in_flight(r["kernel"]) == [] and _slots_in_flight(clamped["kernel"]) != []


def test_toy_queue_order_and_descriptor():
    """chain: three product batches, the second reading the first; a transfer of a column range."""
    r = toy("chain")
    e = r["entry"]
    assert {"S11", "S12", "E7c"} <= r["fired"]
    # S11: `second` reads `first` on the same engine -> no wait between them; S12: one wait, for the batch submitted last
    assert any(n.startswith("S11 batch:second") for n in r["notes"]) and any(n.startswith("S12 ") for n in r["notes"])
    assert e.count("H.wait_hmx(") == 1 and "H.wait_hmx(side_ticket)" in e
    assert e.index("first_ticket = ") < e.index("second_ticket = ") < e.index("side_ticket = ") < e.index("H.wait_hmx(side_ticket)")
    assert toy("chain", off=["S11"])["entry"].count("H.wait_hmx(") > 1 and toy("chain", off=["S12"])["entry"].count("H.wait_hmx(") > 1
    # E7c: descriptor of a column range of a tensor (width elements per row) into a narrower field row (128 floats)
    assert "src_offset=((initial * 64) * width + hb) * 4, dst_offset=0 * 32768, rows=64, row_elements=hb_valid, src_stride=width * 4, dst_stride=512" in e
    rows = toy("chain", [("T[c.start:c.start + 64, hb:hb + hb.count]", "T[c.start:c.start + 64, :]"), ("(c.slots, 64, 128)", "(c.slots, 64, 96)")])
    assert "E7c" not in rows["fired"] and "src_offset" not in rows["entry"]


def test_toy_task_group_and_marks():
    """crew: a block next to a group of two tasks in a lane loop whose tile size is a run-time value; marks."""
    r = toy("crew")
    e = r["entry"]
    assert {"F2", "T1", "E16", "E18"} <= r["fired"]
    status = {a["id"]: a["status"] for a in r["assumptions"]}
    assert status["A6"] == status["A7"] == "verified"
    # T1: thread j runs task j // lanes of lane j % lanes with its own scratch slot
    split = r["kernel"].split("def halves_split")[1].split("@H.")[0]
    assert split.split(":\n", 1)[1].split("\n") [:6] == ["    lane = tid % lanes", "    wave = tid // lanes", "    if wave == 0:",
                                                        "        left_half(lane, tid, b)", "    else:", "        right_half(lane, tid, b, 32)"]
    assert "H.work_run(halves_split, H.min(hb_size, 2 * hb_valid), hb_valid, b)" in e
    # F2: on a full lane tile the block and the group are one dispatch; on a short one the block runs first
    assert "            if 2 * hb_valid <= hb_size:\n                H.work_run(bring, hb_valid, b, T, hb, c_start)\n                H.work_run(halves_split" in e
    assert "            else:\n                H.work_run(bring__halves, hb_valid, 1, hb_valid, b, T, hb, c_start, 1, hb_valid, b)" in e
    apart = toy("crew", off=["F2"])
    assert "F2" not in apart["fired"] and "bring__halves" not in apart["kernel"] and "T1" in apart["fired"]
    # E16: the lane tile size is known at run time only: a counted while loop; a constant size gives a stepped loop
    assert "    hb_size = H.min(workers, heads)\n    hb = H.scalar(\"int32\", 0)\n    while hb < heads:" in e and "        hb = hb + hb_size" in e
    fixed = toy("crew", tiles__hb__size=6)
    assert "E16" not in fixed["fired"] and "for hb in H.serial(0, heads, 6):" in fixed["entry"]
    # E18: mark 0 before the first event, then one after every event, numbered in emission order
    assert [int(x.split(")")[0]) for x in e.split("H.profile_mark(")[1:]] == [0, 1, 2, 3, 4] and e.count("if trace:") == 5
    quiet = toy("crew", [('@TW.kernel(marks="trace")', "@TW.kernel")])
    assert "E18" not in quiet["fired"] and "profile_mark" not in quiet["entry"]
    # A7: a task that reads its scratch before writing it would see another task's data after a split: not split
    stale = toy("crew", [("    H.store_vector(b.tmp[scr, :64], H.load_vector(b.x[src, :64]))\n    H.store_vector(b.y[src, lo:lo + 32]", "    H.store_vector(b.y[src, lo:lo + 32]")])
    listed = [a for a in stale["assumptions"] if a["id"] == "A7"][0]
    assert listed["status"] == "unverified" and "tmp in right_half" in listed["detail"] and "halves_split" not in stale["kernel"] and "T1" not in stale["fired"]
    # ... and so would a task that writes only part of what it reads
    part = toy("crew", [("def right_half(src, scr, b, lo):\n    H.store_vector(b.tmp[scr, :64]", "def right_half(src, scr, b, lo):\n    H.store_vector(b.tmp[scr, :32]")])
    assert [a for a in part["assumptions"] if a["id"] == "A7"][0]["status"] == "unverified" and "halves_split" not in part["kernel"]
    # a write made row by row in a constant loop covers the rows it ran over
    rows = toy("crew", [("def left_half(src, scr, b):\n    H.store_vector(b.tmp[scr, :64], H.load_vector(b.x[src, :64]))",
                         "def left_half(src, scr, b):\n    for i in H.serial(0, 64, 2):\n        H.store_vector(b.tmp[scr, i:i + 1], H.load_vector(b.x[src, i:i + 1]))\n"
                         "        H.store_vector(b.tmp[scr, i + 1:i + 2], H.load_vector(b.x[src, i + 1:i + 2]))")])
    assert [a for a in rows["assumptions"] if a["id"] == "A7"][0]["status"] == "verified"



def test_scratch_order_is_conservative():
    """Forms the write-before-read check does not model must come out unverified (and then nothing is split)."""
    L = "def left_half(src, scr, b):\n    H.store_vector(b.tmp[scr, :64], H.load_vector(b.x[src, :64]))\n    H.store_vector(b.y[src, 0:32], H.load_vector(b.tmp[scr, 0:32]))\n"
    head = "def left_half(src, scr, b):\n"
    cases = {
        # the loop variable reaches 62, one past the rows written, when the step does not divide the extent
        "step": head + "    H.store_vector(b.tmp[scr, 0:62], H.load_vector(b.x[src, 0:62]))\n    for i in H.serial(0, 63, 2):\n"
                       "        H.store_vector(b.y[src, i:i + 1], H.load_vector(b.tmp[scr, i:i + 1]))\n",
        # the same test text before a loop and inside it, where the loop changes the tested name
        "guard": head + "    c = src\n    if c > 0:\n        H.store_vector(b.tmp[scr, :64], H.load_vector(b.x[src, :64]))\n    for i in H.serial(4):\n"
                        "        if c > 0:\n            H.store_vector(b.y[src, 0:32], H.load_vector(b.tmp[scr, 0:32]))\n        c = 1\n",
        # a helper called in an assignment: its accesses are in its own names
        "assigned": "def put(b, scr, src, n):\n    H.store_vector(b.tmp[scr, 0:n], H.load_vector(b.x[src, 0:n]))\n    return n\n\n\n@H.inline\n" + head
                    + "    n = 64\n    r = put(b, scr, src, 8)\n    H.store_vector(b.y[src, 0:n], H.load_vector(b.tmp[scr, 0:n]))\n",
        # keyword arguments
        "keyword": "def put(b, scr, src, n):\n    H.store_vector(b.tmp[scr, 0:n], H.load_vector(b.x[src, 0:n]))\n\n\n@H.inline\n"
                   "def get(b, scr, src, n):\n    H.store_vector(b.y[src, 0:n], H.load_vector(b.tmp[scr, 0:n]))\n\n\n@H.inline\n" + head
                   + "    put(b, scr, src, n=8)\n    get(b, scr, src, n=64)\n",
        # a field subscripted twice: the scan sees the first subscript only
        "chained": head + "    H.store_vector(b.tmp[scr][0:8], H.load_vector(b.x[src, 0:8]))\n    H.store_vector(b.y[src, 0:32], H.load_vector(b.tmp[scr, 0:32]))\n",
        # an iteration that can be cut short does not write every row
        "break": head + "    for i in H.serial(64):\n        if i > src:\n            break\n        H.store_vector(b.tmp[scr, i:i + 1], H.load_vector(b.x[src, i:i + 1]))\n"
                        "    H.store_vector(b.y[src, 0:32], H.load_vector(b.tmp[scr, 0:32]))\n",
    }
    for name, text in cases.items():
        r = toy("crew", [(L, text)])
        a7 = [a for a in r["assumptions"] if a["id"] == "A7"][0]
        assert a7["status"] == "unverified", (name, a7)
        assert "halves_split" not in r["kernel"] and "T1" not in r["fired"], name
    # the modelled forms still pass: a step that divides the extent, a helper called as a statement with positional arguments
    good = head + "    for i in H.serial(0, 64, 2):\n        H.store_vector(b.tmp[scr, i:i + 2], H.load_vector(b.x[src, i:i + 2]))\n" \
                  "    H.store_vector(b.y[src, 0:32], H.load_vector(b.tmp[scr, 0:32]))\n"
    assert [a for a in toy("crew", [(L, good)])["assumptions"] if a["id"] == "A7"][0]["status"] == "verified"
    good = "def put(b, scr, src, n):\n    H.store_vector(b.tmp[scr, 0:n], H.load_vector(b.x[src, 0:n]))\n\n\n@H.inline\n" + head \
           + "    put(b, scr, src, 64)\n    H.store_vector(b.y[src, 0:32], H.load_vector(b.tmp[scr, 0:32]))\n"
    assert [a for a in toy("crew", [(L, good)])["assumptions"] if a["id"] == "A7"][0]["status"] == "verified"
    short = good.replace("put(b, scr, src, 64)", "put(b, scr, src, 8)")
    assert [a for a in toy("crew", [(L, short)])["assumptions"] if a["id"] == "A7"][0]["status"] == "unverified"

def test_toy_stream_block():
    """duet: a worker on the matrix thread next to vector workers, sharing a ring under its own protocol."""
    r = toy("duet")
    e = r["entry"]
    assert {"S14", "E14"} <= r["fired"] and "S8" not in r["fired"]
    # S14: the stream block starts where it is written, the blocks after it run alongside, it is waited at the end
    assert e.index("H.hmx_run(drainer, b, st, n, cancel=st.ctl[0])") < e.index("H.work_run(filler, workers, b, st, src, n)") < e.index("H.wait_hmx_run()")
    assert e.rstrip().endswith("H.wait_hmx_run()")          # E14: no transfer anywhere, no closing drain
    assert sum(a["id"] == "A3" and a["status"] == "unverified" for a in r["assumptions"]) == 2
    assert "protocol" in toy_refused("duet", [('writes=("ring",), protocol=("ring",))', 'writes=("ring",))')])


def test_feature_export_needs_element_types():
    from tw.features import FeatureError
    try:
        variant("gemm_prefill", tensors={"W": "float16"})
    except FeatureError as error:
        assert "X" in str(error)
    else:
        raise AssertionError("a missing element type was guessed")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
