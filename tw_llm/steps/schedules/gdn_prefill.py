"""Cost model, kernel interface, on-chip buffers and generator data of the blocks of GDN prefill (the serial program and the formulas of its
blocks: examples/gdn_prefill.py).  Read by the step solver (solve.py) and the generator (generate.py) through serial_front.load(); runs in the
namespace of the tables of the serial program."""
GROUP = 6                                      # workers = heads per group
SIGNATURE = ("Q: H.Tensor, K: H.Tensor, V: H.Tensor,\n                gates: H.Tensor, betas: H.Tensor, S0: H.Tensor,\n                S1: H.Tensor, output: H.Tensor, workers=6, "
             "tokens: H.Dynamic(max=1024, multiple_of=64) = 960, trace_buffers=False, profile_phases=False, skip=0, nodma=0")
BLOCK_DIR = "blocks/gdn"                       # block code, relative to tw_llm/steps
SOURCE = "tilelang/examples/hexagon/gdn_prefill_v3/kernel_m6.py"

# Prices of one instance (one head, one chunk) on v81 phone, µs.  Vector blocks: single-phase device sessions of dev-gdn-prefill-v3-20261210 (status.txt
# lines 179, 240, 257: T960, no DMA, no HMX, the handshake skeleton subtracted; 90 group steps per run) divided by 90; p3: the derived pick's own
# price (dev-block-derive3-20261220 pick-gdn-v3.json).  p_state_pack: not measured alone, estimated (a part of the "p1a + state pack" number).
# Matrix blocks: tile counts x calib-H (matrix:hmx_tile, matrix:hmx_out).  These are prices for the model, not results.
PRICES = {"p_state_pack": 6.0, "p1a": (201.0 - 36.0) / 90, "p1b": 122.0 / 90, "p2": 225.0 / 90, "p3": 1.114, "p4": 81.0 / 90, "p5": 81.0 / 90, "p6": 259.0 / 90}
# Code between the blocks: one step of the resident form (barrier through atomics; skeleton 90 µs over 285 steps at T960), one step of the
# stepjob form (work_run fork / join + hmx_run start and wait: coordinator:dispatch_stream + hmx_block of dev-gdn-outer-20261218/calib/outer.json),
# DMA submit (coordinator:dma_submit), start of the kernel.
FORM_PRICES = {"resident_step": 0.30, "stepjob_step": 0.28 + 0.34, "dma_submit": 0.12, "call": 5.0}
SHAPES = [256, 512, 960, 1024, 2048]
# once before the step loop (main thread), after the record is allocated
INIT = ["H.hmx_scales(b.scales[0:128], 1.0)"]
WORKER_PROLOGUE = ["H.stack_budget(16384)", "H.dma_lean_queue()"]           # kernel_m6.py:437-438

# Blocks: the text the generator writes for one instance (call), the tile counts of a matrix block (work, its price), where inline code
# comes from (source), buffers a block's code names but does not use here (unused).  {n}: heads of the group;  {lp}, {bf}: slot of the
# instance's chunk;  {has_next}: the chunk is not the last;  {start}: first token of the chunk;  {hb}: first head of the group;  {head}: the
# worker's head.  Block code: blocks/gdn/<name>.py (kernel_m6 phases, p3 derived).
BLOCK_CALLS = {
    "fetch_state":  dict(call="fetch_state(tid, b, S0, g, {head})"),
    "p_state_pack": dict(call="p_state_pack(tid, b, g)"),
    "fetch_gb":     dict(call="fetch_gb(b, gates, betas, g, {bf}, {hb}, {n}, {start})"),
    "fetch_qkv":    dict(call="fetch_qkv(tid, b, Q, K, V, g, {bf}, {hb}, {start})"),
    "p1a":          dict(call="p1a(tid, b, g, {lp}, {bf})"),
    "hmx_kk":       dict(call="hmx_kk(b, g, {n})", work=dict(tile_mul=16, tile_out=4)),
    "p1b":          dict(call="p1b(tid, b, g, {bf})"),
    "hmx_h1":       dict(call="hmx_h1(b, g, {n})", work=dict(tile_mul=56, tile_out=14)),
    "p2":           dict(call="p2(tid, b, g)"),
    "p3":           dict(call="p3(tid, b, g, {bf})"),
    "hmx_h2":       dict(call="hmx_h2(b, g, {n})", work=dict(tile_mul=58, tile_out=24)),
    "p4":           dict(call="p4(tid, b, g)"),
    "p5":           dict(call="p5(tid, b, g)"),
    "store_out":    dict(call="H.dma_submit(dst=output[{start}:{start} + 64, {head}, :], src=b.out[g, tid])", source="kernel_m6.py:548 (inline in job_hvx)"),
    # its second loop (k k^T of the next chunk) runs 0 times here: hmx_kk is a block of its own
    "hmx_h3":       dict(call="hmx_h3(b, g, {n}, {lp}, 0)", work=dict(tile_mul=32, tile_out=16), unused=["k", "ktw", "kk"]),
    "p6":           dict(call="p6(tid, b, g, {lp}, {has_next}, 0)"),
    "store_state":  dict(call="H.dma_submit(dst=S1[{head}], src=b.sr[g, tid])", source="kernel_m6.py:563 (inline in job_hvx)"),
}

# On-chip buffers (shape, dtype, layout): G = groups of a plan, GROUP = heads per group.  slot="chunk": slot c % 2 of chunk c (the chunk
# "-1" of the blocks before the loop is slot 1);  shared: one copy for the whole group (written by worker 0);  temp: per worker, inside one
# block only.
buf = lambda shape, dtype, layout, **kw: dict(shape=shape, dtype=dtype, layout=layout, **kw)
BUFFERS = dict(
    qr=buf("(G, 2, GROUP, 64, 128)", "float32", "ROW", slot="chunk"),
    kr=buf("(G, 2, GROUP, 64, 128)", "float32", "ROW", slot="chunk"),
    vr=buf("(G, 2, GROUP, 64, 128)", "float32", "ROW", slot="chunk"),
    sr=buf("(G, GROUP, 128, 128)", "float32", "ROW"),
    out=buf("(G, GROUP, 64, 128)", "float32", "ROW"),
    graw=buf("(G, 2, 64, GROUP)", "float32", "ROW", slot="chunk", shared=True),
    braw=buf("(G, 2, 64, GROUP)", "float32", "ROW", slot="chunk", shared=True),
    gv=buf("(G, GROUP, 64)", "float32", "ROW"),
    beta=buf("(G, GROUP, 64)", "float32", "ROW"),
    scan=buf("(G, GROUP, 64)", "float32", "ROW"),
    gamma=buf("(G, GROUP, 64)", "float16", "ROW"),
    lam=buf("(2, G, GROUP, 64)", "float32", "ROW", slot="chunk"),
    lamh=buf("(G, GROUP, 64)", "float16", "ROW"),
    decay_a=buf("(G, GROUP, 64, 64)", "float16", "ROW"),
    q=buf("(G, GROUP, 64, 128)", "float16", "R128"),
    qp=buf("(G, GROUP, 64, 128)", "float16", "R128"),
    k=buf("(G, GROUP, 64, 128)", "float16", "R128"),
    kp=buf("(G, GROUP, 64, 128)", "float16", "R128"),
    ktw=buf("(G, GROUP, 128, 64)", "float16", "W64"),
    kc=buf("(G, 2, GROUP, 64, 128)", "float16", "B64", slot="chunk"),
    state=buf("(G, GROUP, 128, 128)", "float16", "B128"),
    kk=buf("(G, GROUP, 64, 64)", "float16", "R64"),
    qk=buf("(G, GROUP, 64, 64)", "float16", "R64"),
    vi=buf("(G, GROUP, 64, 128)", "float16", "R128"),
    oi=buf("(G, GROUP, 64, 128)", "float16", "R128"),
    inv=buf("(G, GROUP, 64, 64)", "float16", "R64"),
    a=buf("(G, GROUP, 64, 64)", "float16", "R64"),
    vp=buf("(G, GROUP, 64, 128)", "float16", "B64"),
    delta=buf("(G, GROUP, 64, 128)", "float16", "B64"),
    dt=buf("(G, GROUP, 128, 64)", "float16", "DT"),
    oa=buf("(G, GROUP, 64, 128)", "float16", "R128"),
    su=buf("(G, GROUP, 128, 128)", "float16", "S128"),
    l10=buf("(G, GROUP, 32, 32)", "float16", "ONE"),
    neg=buf("(G, GROUP, 32, 32)", "float16", "ONE"),
    prod=buf("(G, GROUP, 32, 32)", "float16", "ONE"),
    kh=buf("(GROUP, 64, 128)", "float16", "ROW", temp=True),          # inside p1a only
    scales=buf("(1024,)", "float16", "ROW", temp=True),               # matrix-engine scale vector, filled once
)

# variant d3: the vector blocks call the derived code of the equations in examples/gdn_prefill.py (blocks/gdn_d3/sources.json: origin and pick
# per site), all inlined into one worker; the sites and variants there are the largest set that fits the worker's stack budget.  A site that
# does not fit (p1b packing, gdn_pq) keeps its block of blocks/gdn.
# hx: float16 rows between a derived map and a derived transpose.
VARIANTS = {"d3": dict(BLOCK_DIR="blocks/gdn_d3", BUFFERS=dict(BUFFERS, hx=buf("(GROUP, 64, 128)", "float16", "ROW", temp=True)))}
