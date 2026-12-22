"""Cost model and kernel interface of GDN prefill (the serial program, its blocks and buffers: examples/gdn_prefill.py).  Read by the step
solver (solve.py) and the generator (generate.py) through serial_front.load(); runs in the namespace of the tables of the serial program."""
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

# variant d3: the vector blocks call the derived code of the equations in examples/gdn_prefill.py (blocks/gdn_d3/sources.json: origin and pick
# per site), all inlined into one worker; the sites and variants there are the largest set that fits the worker's stack budget.  A site that
# does not fit (p1b packing, gdn_pq) keeps its block of blocks/gdn.
VARIANTS = {"d3": dict(BLOCK_DIR="blocks/gdn_d3")}
