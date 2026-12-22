"""KDA prefill (chunk 64) as a lag-pipeline serial program (batch C of sched-allops, 2026-12-21).  Solver: steps/lag.py (with stride).
kernel() (dev-ssd-kda-20261222) writes the outer schedule of a plan of the code form (PLANS) into the block text of the batch-2 derived kernel;
the core plan (tail split) keeps the core outer of that text unchanged.

Serial meaning, per item = (chunk c, group of up to 6 heads, one head per worker):
    1 A   fetch q k v g beta (DMA), G = cumsum g (kda_g), gated operands (kda_a, kda_l, kda_rk: derived), packing (hand), diagonal blocks (hand)
    2 H1  P = bkg S^T, O_inter = qg S^T, A_qk / A_kk off-diagonal, T_10 (matrix, hmx_submit; transpose_rhs, row_bytes)
    3 B   R = beta v - P (kda_r: derived)
    4 H2  v_new = T R (matrix)
    5 C   v_new -> weight tiles (hand) and v_new^T (tr_kn: derived)
    6 H3  O_intra = A_qk v_new, dS = v_new^T kd (matrix)
    7 D   O = s (O_inter + O_intra), store O (kda_o: derived); S = S e^G_C + dS (kda_s: derived); S^T tiles for the next chunk (row_half, tr_kn)
    per batch of resident heads: S0 in / S1 out (phase_init / phase_final)
Carried per head: the state s and its tiles scol ("head" buffers): item i + P (same heads, next chunk) reads what item i wrote; P = resident groups.
Core (tilelang/examples/hexagon/kda_prefill/kernel.py:500-580, frozen): 6 resident heads (P = 1), per chunk 4 work_runs and 3 HMX batches each waited
right away (stride 4: A | H1 after | B | H2 after | C | H3 after | D), and the tail split of a partial batch (phase_a_split).
"""
import math

ORDER = ["A", "H1", "B", "H2", "C", "H3", "D"]
ENGINE = {"A": "vector", "H1": "matrix", "B": "vector", "H2": "matrix", "C": "vector", "H3": "matrix", "D": "vector"}
SLOT = ["v", "g", "beta", "qg_t", "bkg_t", "kd_ct", "lq_t", "lk_t", "rk_ct", "aqk_t", "t_t", "akk10_t", "x_t", "negt11_t", "p_t", "ointer_t", "r_ct",
        "vnew_t", "vnew_ct", "vnewt_t", "ointra_t", "ds_t"]
READS = {"A": [], "H1": ["bkg_t", "qg_t", "scol@prev", "lq_t", "rk_ct", "lk_t", "t_t", "negt11_t", "aqk_t"], "B": ["p_t", "beta", "v"], "H2": ["t_t", "r_ct"],
         "C": ["vnew_t"], "H3": ["aqk_t", "vnew_ct", "vnewt_t", "kd_ct"], "D": ["ointer_t", "ointra_t", "g", "ds_t", "s@prev"]}
WRITES = {"A": ["v", "g", "beta", "qg_t", "bkg_t", "kd_ct", "lq_t", "lk_t", "rk_ct", "aqk_t", "t_t", "negt11_t"],
          "H1": ["p_t", "ointer_t", "aqk_t", "akk10_t", "x_t", "t_t"], "B": ["r_ct"], "H2": ["vnew_t"], "C": ["vnew_ct", "vnewt_t"], "H3": ["ointra_t", "ds_t"],
          "D": ["s", "scol"]}
BUFFERS = {**{w: "slot" for w in SLOT}, "s": "head", "scol": "head"}
WORKERS = 6
# bytes per head (the batch-2 derived kernel record, dev-derive-allops2-20261221/kda_prefill/kernel/kernel.py): slot buffers, head buffers, worker temps
SLOT_BYTES, HEAD_BYTES, TEMP_BYTES = 309504, 98304, 459904
WORKSPACE_EXTRA = 174027                         # compiler workspace = record + this (batch-2 T960_H32: 5380299)
CAPACITY = 8 * 1024 * 1024 - 256 * 1024 - WORKSPACE_EXTRA

SHAPES = [dict(T=t, H=h) for t, h in ((64, 32), (192, 32), (256, 32), (512, 32), (960, 32), (1024, 16), (1024, 32), (1024, 64), (2048, 32), (4096, 32))]
TAG = lambda s: f"T{s['T']}_H{s['H']}"
HEADS = lambda s: s["H"]
CHUNKS = lambda s: s["T"] // 64
RESIDENT = lambda s, plan: min(s["H"], WORKERS * plan["groups"])
P = lambda s, plan: math.ceil(RESIDENT(s, plan) / (min(WORKERS, RESIDENT(s, plan)) * plan["hpw"]))
ONCHIP = lambda s, p: WORKERS * (SLOT_BYTES * p["slots"] + HEAD_BYTES * p["groups"] + TEMP_BYTES)

# ---- prices (µs per head and chunk).  A scale and fixed: fitted to the 10 core KDA times (dev-qfp-fix-full-rerun-20261210 perf-table,
# scripts/fit_kda.py of dev-sched-allops-c-20261221).  B, C, D relative to A and the A split fractions: the phase profile of the generated kernel
# (dev-kda-compiler-b2-20261202 profile-gen-vs-self.json, W6-kimi and W1 sub-phases).  H1..H3: the same profile per head (submission dominated:
# 6 / 1 / 2 hmx_submit per head on the main thread; calib-H coordinator:hmx_submit 0.384 µs).  step: work_run fork / join (Mamba2 profile).
# dev-ssd-kda-20261222 refit (scripts/fit_kda_nubia.py, kda/fit-nubia.json): A, fixed and split_extra fitted to 30 nubia v79 times (session sk-k1:
# core plan, code form groups 1 stride 4, code form groups 2 stride 2; mean |error| 0.77 %, max 2.7 %).  The vivo fit (A 94.938, fixed 79.653,
# no split_extra) priced the core's tail split as an ideal spread of A; on the phone the split tail is no faster than an unsplit one (sk-k1: core
# split vs groups 1 no split within 0.5 % on the 7 H32 shapes), so a split tail item pays split_extra on top of the ideal spread.
PRICES = {"A": 98.566, "B": 98.566 * 457.1 / 10715.5, "C": 98.566 * 312.3 / 10715.5, "D": 98.566 * 1237.9 / 10715.5,
          "H1": 895.2 / 90 / 6 - min(6 * 0.384, 895.2 / 90 / 6), "H2": 244.9 / 90 / 6 - min(1 * 0.384, 244.9 / 90 / 6),
          "H3": 374.7 / 90 / 6 - min(2 * 0.384, 374.7 / 90 / 6), "matrix_job": 0.0, "matrix_wait": 0.2, "step": 2.085,
          "batch_fixed": 19.17, "fixed": 80.801, "split_extra": 52.422,
          # block variant: plan["ct"] = the kd16 -> kd_ct and vnew16 -> vnew_ct tile packs of A / C as the derived kda_ct block (derive batch 3,
          # rank 1) instead of H.convert_layout.  Extra µs per head and chunk of A, by outer form (fitted, scripts/fit_kda_ct.py, kda/fit-ct.json)
          # and the split tail with it (the core's phase_a_split with H.convert_layout pays split_extra, with kda_ct split_extra_ct)
          "A_ct_core": 0.089, "A_ct_code": 0.84, "split_extra_ct": -2.926,        # fit: mean |error| 0.28 %, max 0.73 % of the with / without ratio, 20 pairs
          # the part of H1..H3 the coordinator pays itself (hmx_submit, calib-H coordinator:hmx_submit 0.384 µs x 6 / 1 / 2 submits per head, capped at the
          # measured price): KDA's products need transpose_rhs / row_bytes, which only H.hmx_submit has (H.hmx_product of an HMX-thread job accepts
          # dst / lhs / rhs / scales / store only: tilelang/tilelang/hexagon/frontend/parser.py:1093), so a concurrent placement hides only the rest
          "H1_serial": min(6 * 0.384, 895.2 / 90 / 6), "H2_serial": min(1 * 0.384, 244.9 / 90 / 6), "H3_serial": min(2 * 0.384, 374.7 / 90 / 6)}          # fit: mean |error| 0.11 %, max 0.45 % over the 10 core shapes; batch_fixed = INIT + FINAL / 6 of the profile
LOAD, OPER, DIAG1 = 2113.5 / 53762.0, 18681.6 / 53762.0, 32967.0 / 53762.0 / 2       # A = load + operands + 2 diagonal blocks (W1 sub-phases)


def VECTOR_US(b, nh, W, plan, p):
    """busiest worker; with plan["split"] an item of nh heads with 2 nh <= W spreads A over the idle workers (core phase_a_load + phase_a_split:
    one more work_run, then max(operands, one diagonal block))"""
    per = math.ceil(nh / W)
    a = p["A"] + (p["A_ct_code" if _code_form(plan) else "A_ct_core"] if plan.get("ct") else 0.0)
    if b == "A" and plan.get("split") and 2 * nh <= WORKERS:          # idle workers of the whole pool (core: 2 nb <= workers)
        return a * (LOAD + max(OPER, DIAG1)) + p["step"] + p.get("split_extra_ct" if plan.get("ct") else "split_extra", 0.0)
    return per * (a if b == "A" else p[b])


def WINDOW_US(s, plan, nwc, p):
    return 0.0


def _offsets(conc):
    """A at 0; each matrix block after its producer's work_run (same step) or beside the next step's work_run; the next vector block one step later"""
    off, t = {"A": 0}, 0
    for mb, vb, c in (("H1", "B", conc[0]), ("H2", "C", conc[1]), ("H3", "D", conc[2])):
        off[mb] = t + (1 if c else 0)
        t = off[mb] + 1
        off[vb] = t
    return off


def CORE(s):
    return dict(off=_offsets((0, 0, 0)), after={"H1": True, "H2": True, "H3": True}, order=["A", "B", "C", "D"], slots=1, hpw=1, groups=1, stride=4,
                split=True, window=CHUNKS(s), ct=False)


def PLANS(s):
    """The code form of kernel(): every matrix block right after its step's work_run (the coordinator submits; a placement beside the next
    work_run would not hide the submission, see H*_serial), slot ring = resident groups (slots == groups: the slot of item i is its group), one
    head per worker, no tail split (the core's split is kept only in the core plan itself).  Strides 1 .. span, job orders forward / backward."""
    off = _offsets((0, 0, 0))
    span = max(off.values()) + 1
    for stride in range(1, span + 1):
        for groups in (1, 2, 3):
            for order in (["A", "B", "C", "D"], ["D", "C", "B", "A"]):
                for ct in (False, True):
                    yield dict(off=off, after={"H1": True, "H2": True, "H3": True}, order=order, slots=groups, hpw=1, groups=groups, stride=stride,
                               split=False, window=CHUNKS(s), ct=ct)
    yield CORE(s)
    yield dict(CORE(s), ct=True)



# ---- code of a plan (dev-ssd-kda-20261222) ----
import json
import re
import sys
import types
from pathlib import Path

ITEM = SLOT + ["s", "scol"]          # buffers of one head of an item: index = slot of the item's head group * W + worker (slots == groups)
SPAN = max(_offsets((0, 0, 0)).values()) + 1


def _self():
    return types.SimpleNamespace(**{k: globals()[k] for k in ("ORDER", "ENGINE", "READS", "WRITES", "BUFFERS")})


def BATCH_STRIDE(s, plan, P):
    """stride of a batch with P items per chunk (a partial last batch has fewer groups than the plan): the plan's stride if it is legal for P
    (slot ring = P: the slot of an item is its head group), else the next larger legal one.  lag.time and kernel() both use it."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import lag
    if plan.get("split"):
        return plan["stride"]
    R = plan["stride"]
    while lag.legal(_self(), dict(plan, stride=R, slots=P), P):
        R += 1
        assert R <= 4 * SPAN, "no legal stride"
    return R


def _func(text, name):
    a = text.index(f"\ndef {name}(")
    a = text.rindex("\n@H.", 0, a) + 1
    b = text.index("\n\n\n", a)
    return a, b


def _items(body, old, new):
    """b.<item buffer>[<old> -> b.<item buffer>[<new>"""
    return re.sub(r"\bb\.(" + "|".join(ITEM) + r")\[" + re.escape(old) + r"\b", lambda m: f"b.{m[1]}[{new}", body)


def _drop(t, name):
    a, b = _func(t, name)
    return t[:a] + t[b + 3:]


def _code_form(plan):
    return (plan["hpw"] == 1 and plan["slots"] == plan["groups"] and not plan.get("split") and all(plan["after"][m] for m in ("H1", "H2", "H3"))
            and plan["off"] == _offsets((0, 0, 0)))


BLOCKS = {"A": ("blk_a(tid, sl_a, b, q, k, v, g, beta, h0 + sl_a, w_a * 64)", "a"), "B": ("blk_b(tid, sl_b, b)", "b"),
          "C": ("blk_c(tid, sl_c, b)", "c"), "D": ("blk_d(tid, sl_d, b, o, h0 + sl_d, w_d * 64, w_d + 1 < n_chunks)", "d")}
MATRIX = {"H1": """with H.hmx_batch():
    H.hmx_submit(dst=b.p_t[sl], lhs=b.bkg_t[sl], rhs=b.scol[sl], mma_mode="shallow")
    H.hmx_submit(dst=b.ointer_t[sl], lhs=b.qg_t[sl], rhs=b.scol[sl], mma_mode="shallow")
    H.hmx_submit(dst=b.aqk_t[sl, 32:64, 0:32], lhs=b.lq_t[sl], rhs=b.rk_ct[sl], transpose_rhs=True, mma_mode="shallow")
    H.hmx_submit(dst=b.akk10_t[sl], lhs=b.lk_t[sl], rhs=b.rk_ct[sl], transpose_rhs=True, mma_mode="shallow")
    H.hmx_submit(dst=b.x_t[sl], lhs=b.akk10_t[sl], rhs=b.t_t[sl, 0:32, 0:32], rhs_tile_interpretation="row_bytes", mma_mode="shallow")
    last = H.hmx_submit(dst=b.t_t[sl, 32:64, 0:32], lhs=b.negt11_t[sl], rhs=b.x_t[sl], rhs_tile_interpretation="row_bytes", mma_mode="shallow")""",
          "H2": """with H.hmx_batch():
    last = H.hmx_submit(dst=b.vnew_t[sl], lhs=b.t_t[sl], rhs=b.r_ct[sl], mma_mode="shallow")""",
          "H3": """with H.hmx_batch():
    H.hmx_submit(dst=b.ointra_t[sl], lhs=b.aqk_t[sl], rhs=b.vnew_ct[sl], mma_mode="shallow")
    last = H.hmx_submit(dst=b.ds_t[sl], lhs=b.vnewt_t[sl], rhs=b.kd_ct[sl], mma_mode="shallow")"""}


def kernel(derived_text, plan, shape_tag=""):
    """the batch-2 derived KDA kernel text with the outer schedule of `plan`.  Core plan: the text unchanged (its outer is the core one, with the
    tail split).  Code form: per batch of W * groups resident heads (W = min(workers, heads), runtime), item i = (chunk i // P, head group i % P),
    step t runs the vector blocks of the items with R * item + off = t in one work_run (job order of the plan), then the matrix blocks of the step's
    items (item order, then serial order) as one HMX batch per head, waited before the next step.  R = BATCH_STRIDE(P) of the batch."""
    shape = next(x for x in SHAPES if TAG(x) == shape_tag)
    # plan["ct"] is a block variant, not an outer: the caller swaps the derived kda_ct block into derived_text (dev-ssd-kda-20261222 kdavar.py)
    if json.dumps(dict(plan, ct=False), sort_keys=True) == json.dumps(CORE(shape), sort_keys=True):
        return derived_text
    assert _code_form(plan), plan
    t = derived_text
    G = plan["groups"]
    t = t.replace('"""BATCH 2', f'"""LAG PLAN (tileweave/tw_llm/steps/lag_programs/kda.py kernel(), dev-ssd-kda-20261222): outer schedule from '
                  f'{json.dumps({k: plan[k] for k in ("stride", "groups", "order")}, sort_keys=True)} {shape_tag}.\nBATCH 2', 1)
    assert t.count("\nSTACK = ") == 1
    t = t.replace("\nSTACK = ", f"\nGROUPS = {G}          # resident head groups (lag plan); item buffers hold GROUPS * 6 heads\nSTACK = ", 1)
    for w in ITEM:
        t, n = re.subn(rf"\b{w}=H.alloc_vtcm\(\(6,", f"{w}=H.alloc_vtcm((6 * GROUPS,", t)
        assert n == 1, w
    # helpers: item buffers indexed by the slot sl, worker temps by tid / scr
    a, e = _func(t, "a_load")
    f = t[a:e].replace("def a_load(tid, b,", "def a_load(tid, sl, b,").replace("dst_offset=tid * 256", "dst_offset=sl * 256")
    t = t[:a] + _items(f, "tid", "sl") + t[e:]
    a, e = _func(t, "a_operands")
    t = t[:a] + _items(t[a:e].replace("def a_operands(tid, b):", "def a_operands(tid, sl, b):"), "tid", "sl") + t[e:]
    a, e = _func(t, "diag_block")
    t = t[:a] + _items(t[a:e].replace("def diag_block(src, scr, b, blk):", "def diag_block(sl, src, scr, b, blk):"), "src", "sl") + t[e:]
    a, e = _func(t, "pack_state")
    f = t[a:e].replace("def pack_state(b, slot):", "def pack_state(b, slot, tid):").replace("b.s16[slot]", "b.s16[tid]")
    t = t[:a] + f + t[e:]
    blk = []
    for ph, nb_, sig in (("phase_b", "blk_b", "(tid, sl, b)"), ("phase_c", "blk_c", "(tid, sl, b)"), ("phase_d", "blk_d", "(tid, sl, b, o, head, t0, has_next)")):
        a, e = _func(t, ph)
        f = t[a:e].replace("@H.worker\n", "@H.inline\n", 1)
        f = re.sub(rf"def {ph}\([^)]*\):", f"def {nb_}{sig}:", f, count=1)
        f = _items(f, "tid", "sl").replace("o[t0:t0 + 64, h0 + tid, :]", "o[t0:t0 + 64, head, :]").replace("pack_state(b, tid)", "pack_state(b, sl, tid)")
        assert "h0" not in f, ph
        blk.append(f)
    for ph in ("phase_init", "phase_final", "phase_a", "phase_a_load", "phase_a_split", "phase_b", "phase_c", "phase_d",
               "trace_a", "trace_h1", "trace_b", "trace_h2", "trace_c", "trace_h3", "trace_d"):
        t = _drop(t, ph)
    assert not re.search(r"\bb\.(" + "|".join(ITEM) + r")\[tid\b", t.split("\n@H.prim_func")[0]), "item buffer still indexed by tid"
    order = plan["order"]
    off = plan["off"]
    # job_step is ONE worker holding every vector block of a step; in the core form those blocks are separate phase workers, each with its own
    # stack_budget(STACK) for register-candidate temporaries.  The merged worker keeps the sum of those allowances (the blocks run one after
    # the other, so the compiled frame is about the largest block's, not the sum: dev-ssd-kda-20261222 T64_H32 + kda_ct/kda_vr, job_step frame
    # 24064 B at 65536 vs 23040 B without the derived blocks; build_kda.sh checks every frame <= 48 KiB of the 64 KiB runner stacks), capped at
    # the parser's maximum 65536.  With STACK alone the temporaries of a block over the allowance go to the DDR workspace (sk-k1: kda_ct/kda_vr
    # in a groups-2 job_step, 167 KB DDR, 1.3-1.45x slower).
    stack = int(re.search(r"^STACK = (\d+)", t, re.M)[1])
    job_stack = plan.get("job_stack") or min(65536, stack * len(order))
    job = ["@H.inline", "def blk_a(tid, sl, b, q, k, v, g, beta, head, t0):", "    a_load(tid, sl, b, q, k, v, g, beta, head, t0)", "    a_operands(tid, sl, b)",
           "    diag_block(sl, tid, tid, b, 0)", "    diag_block(sl, tid, tid, b, 1)", "", "", *("\n".join(blk) + "\n\n").splitlines(),
           "@H.worker",
           "def job_init(tid, nworkers, b, s0, h0, nb, W):", "    H.stack_budget(STACK)", "    for kk in H.serial(GROUPS):", "        sl = kk * W + tid",
           "        if sl < nb:", "            t = H.dma_submit(dst=b.s[sl], src=s0[h0 + sl])", "            H.wait_dma(t)", "            pack_state(b, sl, tid)", "", "",
           "@H.worker",
           "def job_final(tid, nworkers, b, s1, h0, nb, W):", "    H.stack_budget(STACK)", "    for kk in H.serial(GROUPS):", "        sl = kk * W + tid",
           "        if sl < nb:", "            t = H.dma_submit(dst=s1[h0 + sl], src=b.s[sl])", "            H.wait_dma(t)", "", "",
           "@H.worker",
           "def job_step(tid, nworkers, b, q, k, v, g, beta, o, h0, nb, W, n_chunks, do_a, w_a, k_a, do_b, k_b, do_c, k_c, do_d, w_d, k_d):",
           f'    """lag plan: the vector blocks of one step in job order {" -> ".join(order)}, one head per worker (slot = head group * W + worker)"""',
           f"    H.stack_budget({job_stack})"]
    for x in order:
        call, v = BLOCKS[x]
        # plan["outline"] == "blocks": each vector block of the step in `with H.outline():` (rule region_outline: its own C function and
        # register allocation, as the separate phase workers of the core form have); default inline
        body = ["        with H.outline():", f"            {call}"] if plan.get("outline") == "blocks" else [f"        {call}"]
        job += [f"    sl_{v} = k_{v} * W + tid", f"    if do_{v} > 0 and sl_{v} < nb:", *body]
    assert t.count("\n@H.prim_func\n") == 1
    t = t.replace("\n@H.prim_func\n", "\n" + "\n".join(job) + "\n\n\n@H.prim_func\n", 1)
    # the batch loop
    a = t.index("    n_batch = H.min(workers, heads)\n")
    e = t.index("    H.drain()", a)
    Rs = {P: BATCH_STRIDE(shape, plan, P) for P in range(1, G + 1)}
    L = [f"    # lag plan (tileweave/tw_llm/steps/lag.py): {json.dumps({k: plan[k] for k in ('off', 'after', 'order', 'slots', 'groups', 'stride')}, sort_keys=True)}",
         f"    # stride per batch with P items per chunk (lag_programs/kda.BATCH_STRIDE): {json.dumps(Rs)}",
         "    W = H.min(workers, heads)", "    n_chunks = tokens // 64", "    h0 = H.scalar(\"int32\", 0)", "    if phase_marks:", "        H.profile_mark(0)",
         "    while h0 < heads:", "        nb = H.min(heads - h0, GROUPS * W)", "        P = (nb + W - 1) // W", f"        R = {Rs[1]}"]
    for P in range(2, G + 1):
        L += [f"        if P == {P}:", f"            R = {Rs[P]}"]
    L += ["        H.work_run(job_init, H.min(nb, W), b, s0, h0, nb, W)", "        if phase_marks:", "            H.profile_mark(1)",
          "        n_items = n_chunks * P", f"        for st in H.serial(R * (n_items - 1) + {SPAN}):"]
    for x in "ABCD":
        v = x.lower()
        L += [f"            j{v} = st - {off[x]}", f"            do_{v} = 0", f"            w_{v} = 0", f"            k_{v} = 0",
              f"            if j{v} >= 0 and j{v} % R == 0 and j{v} // R < n_items:", f"                do_{v} = 1", f"                w_{v} = (j{v} // R) // P",
              f"                k_{v} = (j{v} // R) % P"]
    L += ["            if do_a + do_b + do_c + do_d > 0:",
          "                H.work_run(job_step, H.min(nb, W), b, q, k, v, g, beta, o, h0, nb, W, n_chunks, do_a, w_a, k_a, do_b, k_b, do_c, k_c, do_d, w_d, k_d)",
          "            last = H.scalar(\"int64\", -2)"]
    for m in sorted(MATRIX, key=lambda m: (-off[m], ORDER.index(m))):       # the step's items in order (a larger offset = an earlier item), then serial order
        v = m.lower()
        L += [f"            j{v} = st - {off[m]}", f"            if j{v} >= 0 and j{v} % R == 0 and j{v} // R < n_items:",
              f"                k{v} = (j{v} // R) % P", f"                for i in H.serial(H.min(W, nb - k{v} * W)):", f"                    sl = k{v} * W + i"]
        L += ["                    " + x for x in MATRIX[m].splitlines()]
    L += ["            m_any = 0"]
    for m in MATRIX:
        v = m.lower()
        L += [f"            if j{v} >= 0 and j{v} % R == 0 and j{v} // R < n_items:", "                m_any = 1"]
    L += ["            if m_any == 1:", "                H.wait_hmx(last)",
          "        H.work_run(job_final, H.min(nb, W), b, s1, h0, nb, W)", "        if phase_marks:", "            H.profile_mark(12)", "        h0 = h0 + GROUPS * W"]
    t = t[:a] + "\n".join(L) + "\n" + t[e:]
    return t
