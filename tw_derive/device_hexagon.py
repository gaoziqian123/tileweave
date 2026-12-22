"""TARGET-DEVICE LAYER: Hexagon v79 (HVX + HMX tiles), with the v81 entries that differ.  Nothing here is derived; nothing in the general
derivation (graph.py, layout.py, derive.py) names a device constant except through this module.  Every entry carries a one-line reason
why it is a fact of the device / its toolchain / its runtime and not a consequence of the equations.

The general part asks the device layer only these questions: how wide is a register and how many are there; what is the bit map of each
memory format; which data movements are primitives (as bit maps); which arithmetic primitive exists in which width; how many registers a
primitive holds while it runs; how memory is allocated past the valid rows.  Device-specific RULES (not facts) are listed in DEVICE_RULES;
at present there are none -- every rule of tw_gen/gen.py follows from the general part plus these facts (see summary.json rule_table).
"""
ARCH = "v79"

# ---------------------------------------------------------------- registers
VBYTES = 128            # HVX vector register = 128 bytes (ISA)
NREGS = 32              # HVX vector registers V0..V31 (ISA)
BYTES = {"float16": 2, "float32": 4}   # element sizes of the two vector float types the HVX ISA computes in


def lanes(dtype):
    return VBYTES // BYTES[dtype]


def regs(dtype, elems=64):
    """registers that hold `elems` elements of dtype"""
    return max(1, elems * BYTES[dtype] // VBYTES)


# ---------------------------------------------------------------- memory formats as bit maps (index bit -> lane bit of a float16 register)
# reason: the formats are what the HMX unit reads/writes (tile: 32 x 32, rows 2r/2r+1 interleaved) and what the runtime allocates; they are
# properties of the matrix unit and of the buffers the operator receives, not of the equations.
FORMAT_LANES16 = {
    "row": (("j", 0), ("j", 1), ("j", 2), ("j", 3), ("j", 4), ("j", 5)),
    "tile": (("i", 0), ("j", 0), ("j", 1), ("j", 2), ("j", 3), ("j", 4)),
    "vec": (("i", 0), ("i", 1), ("i", 2), ("i", 3), ("i", 4), ("i", 5)),
    "diag": (("i", 0), ("j", 0), ("j", 1), ("j", 2), ("j", 3), ("j", 4)),
}
FORMAT_AXES = {"row": "ij", "tile": "ij", "vec": "i", "diag": "i"}
TILE_ROWS = 32          # HMX allocates and reads a tile buffer in whole 32-row tiles (rows up to the next multiple of 32 exist)
VEC_ALLOC_ROWS = 64     # the runtime allocates a per-row (vec) buffer in whole 64-row registers (align_up(top, 64) in the caller)
SCRATCH_DTYPE = "float16"   # the private per-thread buffer the runner hands to a block holds float16 rows (runner contract)
SCRATCH_FMT = "row"


# ---------------------------------------------------------------- data-movement primitives as maps of a layout (lanes, set of register bits)
# reason: these are the HVX permute instructions (vdeal, vshuff) and conversions (vcvt hf->sf pair, qf32->hf); which bit permutations the
# ISA offers in one instruction is a hardware fact.
PRIMITIVES = ("unzip", "zip", "widen", "narrow", "cast", "uncast")


def step(L, prim, width):
    """all results of one primitive on layout L = (lanes, regs) of the given width (a choice of the register bit where it pairs registers)"""
    lanes_, regs_ = L
    lay = lambda a, b: (tuple(a), frozenset(b))
    if prim == "unzip" and width == "float16":
        return [lay(lanes_[1:] + (r,), (regs_ - {r}) | {lanes_[0]}) for r in regs_]
    if prim == "zip" and width == "float16":
        return [lay((r,) + lanes_[:5], (regs_ - {r}) | {lanes_[5]}) for r in regs_]
    if prim == "widen" and width == "float16":
        return [lay(lanes_[1:], regs_ | {lanes_[0]})]
    if prim == "cast" and width == "float16":
        return [lay(lanes_[:5], regs_ | {lanes_[5]})]
    if prim == "narrow" and width == "float32":
        return [lay((r,) + lanes_, regs_ - {r}) for r in regs_]
    if prim == "uncast" and width == "float32":
        return [lay(lanes_ + (r,), regs_ - {r}) for r in regs_]
    return []


# ---------------------------------------------------------------- arithmetic primitives: widths
EXP2_TYPES = ("float16",)     # the self library has exp2 on float16 registers only (self_hvx_exp2_f16)
INV_TYPE = "float32"          # reciprocal exists on float32 only (self_hvx_inverse_f32)
SUM_ACC = "float32"           # the lane-sum primitive accumulates in qf32 (self_hvx_lane_sum_add_qf32)
SUM_IN_TYPES = ("float16", "float32")   # reason: float16 registers go through the qf32 lane-sum primitives (rule_lane_sum.py lane_sum_add); float32 registers
                              # are added into an IEEE float32 state with self_hvx_add_f32 and finished by the float32 rotate-add tree
                              # self_hvx_reduce_sum_f32_ascending (hvx_vector_impl.h; HexTile reduce_sum numeric "halves_fp32_ascending", as the
                              # gdn_decode / fa_decode_v2 kernels use it) (2026-12-21 derive-allops2; before: float16 only)
SUM_F32_FINISH = "halves_fp32_ascending"   # reason: the HexTile reduce_sum policy of a shape=(64,) float32 register pair: low + high, then the ascending tree
EXP_TYPES = ("float32",)      # reason: natural exp exists on float32 registers only (self_hvx_exp_f32 = ggml hvx_vec_exp_f32; HexTile exp numeric "hvx_f32") (2026-12-21)
LOG_TYPES = ("float32",)      # reason: natural log exists on float32 registers only (self_hvx_log_f32 = ggml hvx-log.h; HexTile log numeric "hvx_f32") (2026-12-21)
FAST_EXP2_PRE = "arg <= 0"    # the fast exp2 numeric computes 2^-|x|: equal to 2^x only for x <= 0 (rule_exp2_neg_fixed.py)


# ---------------------------------------------------------------- registers a primitive holds while it runs (v79 self library, inlined)
# consts: splat constants the primitive uses (identified by bit pattern, so two primitives that use the same constant share it);
# temps: peak number of vector registers live inside one evaluation, the result included (operands dead after their last use);
# state: registers of a reduction state per row.
# reason: these are counts of the instruction sequences in hexagon/library/self/include/self/*.h -- implementation facts of the primitives.
PRIM_REGS = {
    # self_hvx_exp2_f16: splats 0.5, -24, E5..E0, 1.0 (9; vzero is trivially rematerialisable, not counted); live k, x_frac, y
    "exp2:any": dict(consts=("h3800", "hce00", "h5082", "h157d", "h20ed", "h2b1b", "h33b0", "h398c", "h3c00"), temps=3),
    # v79: hvx_f16_neg_fixed lowers to exp2_f16(neg_abs(x)): one more splat (0x8000)
    "exp2:neg": dict(consts=("h3800", "hce00", "h5082", "h157d", "h20ed", "h2b1b", "h33b0", "h398c", "h3c00", "h8000"), temps=3),
    # self_hvx_inverse_f32: splats 0x7EEEEBB3, 2.0f; live i, r, one product
    "inv": dict(consts=("w7eeeebb3", "w40000000"), temps=3),
    # self_hvx_lane_sum_add_qf32: splat 1.0 (0x3c00), the product pair (2 qf32 registers) transient; state one qf32 register per row
    "sum_j": dict(consts=("h3c00",), temps=2, state=1, format_lost_in_memory=True),   # a stored qf32 register comes back as IEEE bits: wrong
                                                                                       # sums (dev-block-gen-20261220 phone; spill.py)
    # float32 row sum (2026-12-21): self_hvx_add_f32 into an IEEE float32 state of 64 lanes (two registers per row); a stored IEEE register comes back
    # unchanged, so the state is not bound to registers; finish: one add and the rotate-add tree (no splat constants)
    "sum_j:float32": dict(consts=(), temps=2, state=2),
    # self_hvx_exp_f32 (hvx_vector_impl.h, ggml hvx_vec_exp_f32): range reduction + degree-6 polynomial, splats ln2 split, 1/ln2, 6 coefficients,
    # limits; live x, k, r, the polynomial (counted from the header; a ranking input only, the bound binds on qf32 states)
    "exp": dict(consts=("w3fb8aa3b", "w3f317200", "w35bfbe8e", "w3f000000", "w3f800000", "w3e2aaaab", "w3d2aaaab", "w3c088889", "w3ab60b61",
                        "w42b17218", "wc2aeac50"), temps=4),
    # self_hvx_log_f32 (hvx_math_ext.h, ggml hvx-log.h): exponent split, mantissa polynomial of degree 9 (splats 127, mask, 1.0 bits, 9 coefficients, ln2)
    "log": dict(consts=("w0000007f", "w007fffff", "w3f800000", "wbbd3787e", "w3d13d0a6", "wbdc33b3b", "w3e2bacf4", "wbe7ffffe", "w3eaaaaab",
                        "wbefffff6", "w3f800000", "w3f317218"), temps=4),
    # lane max: vmax with the state, no temporaries; state one register per row (pair order: per pair of rows, see layout)
    "max_j": dict(consts=(), temps=0, state=1),
    # vdeal / vshuff of a register pair: in place, 2 in 2 out (scalar control)
    "zip": dict(consts=(), temps=2), "unzip": dict(consts=(), temps=2),
    # float16 -> float32 widen (vmpy hf x 1.0 into an sf pair): splat 1.0, the pair
    "widen": dict(consts=("h3c00",), temps=2), "cast": dict(consts=("h3c00",), temps=2),
    # float32 -> float16 via qf32: two qf32 registers, one result
    "narrow": dict(consts=(), temps=2), "uncast": dict(consts=(), temps=2),
}
PRIM_REGS_V81 = {"exp2:neg": dict(consts=("h7fff", "h4e40", "h2800", "h03ff", "h3b6a", "hcee3", "h6400", "h1400"), temps=4)}
# reason (2026-12-21 dev-sched-allops-fix): vector instructions of one 64-lane exp2 evaluation per lowering and architecture, counted in
# hexagon/library/self/include/self/hvx_vector_impl.h (self_hvx_exp2_f16: clamp, floor, 6-step qf16 Horner, exponent insert = 24) and
# hvx_exp2_fixed.h (self_hvx_exp2_neg_fixed_f16: on v81 the fixed-point sequence of upstream fa_exp2_neg_f16 = 12; below v81 it IS
# self_hvx_exp2_f16 on -|x| = 25).  Used by arch_pick.py to choose between two derived variants that differ only in the exp lowering
# ('a' = numeric hvx_f16, 'n' = hvx_f16_neg_fixed; the 'n' variant exists only when the derivation proved the argument <= 0).
# reason (2026-12-22 dev-exp2-derive-v79-20261222): v79 "neg" 25 -> 12.  hexagon/library/self/include/self/hvx_exp2_fixed.h now takes the
# fixed-point sequence for __HVX_ARCH__ >= 79 (merged 2026-12-21, hexagon-build/results/dev-exp2-v79-merge-20261222/REPORT.md): v79 uses the
# truncating Q6_Vh_equals_Vhf where v81 uses Q6_Vh_equals_Vhf_rnd, one instruction for one, so the count is the v81 one.  (PRIM_REGS
# "exp2:neg", the register model the derivation uses, still describes the old v79 lowering; not changed here.)
EXP2_OPS = {"v79": {"any": 24, "neg": 12}, "v81": {"any": 24, "neg": 12}}
# reason (2026-12-22 dev-exp2-derive-v79-20261222, nubia v79 phone): the v79 toolchain (hexagon-clang 21.0.04, -O2/-O3 with -mllvm
# -disable-handle-qfp, the FA C-flag rule) miscompiles the qf32 lane-sum states (HexTile lowering rule lane_sum: self_hvx_lane_sum_*_qf32) of
# a derived block that uses the fixed-point exp2 ('n'): FA decode fad_exp nPb4u1nt_k (dev-allops-fix2-20261222: rows 2/3 of a quad ~2^106,
# n1_inf NMSE 0.330) and FA prefill softmax kPPb4u1nt (this batch: S960 / S2048 causal NMSE 0.52, dense right).  Same code with lane_sum off
# (IEEE lane sums) is right on the phone (S960 causal 4.45e-7 = core), and still faster than the 'a' twin (S960 dense 2240 vs 2480 us);
# v81 runs the same code right (vivo derive3).  False = the pick keeps its 'n' twin but is generated with lowering rule lane_sum off
# (arch_pick.lowering_disable).  Architectures not listed: True (v85 assumed as v81, not measured).
QF32_LANE_SUM_WITH_FIXED_EXP2 = {"v79": "checked", "v81": True}
# reason (2026-12-22 dev-fa-gap-v79-20261222, narrowing of the line above; v79 was False): the error is a toolchain error that depends on the
# whole code shape, not on one source form.  Reproduced on hexagon-sim v79 with the EXACT package objects (sim/unit/run_obj.sh: the two softmax
# callbacks of the packaged fa_prefill.c.o, buffers in the simulator VTCM): kPPb4u1nt (qf32 lane sums) wrong (S960 causal: the 62 tokens of the
# first segment whose lane-sum state has lanes that stay exactly zero while all-masked 64-column chunks are added, sum ~2^111; spike inputs
# wrong in every segment), the phone result; the same C compiled with the inner worker NOT inlined into its callback, or with -O1, is right; the
# twins kPRb4u1nt / kRPb4u1nt / kRRb4u1nt (same flags, same library) are right, although kRP feeds its lane sums exactly as kPP does (exp2 in
# pair order, unzip, lane_sum_add_qf32).  "checked" = qf32 lane sums stay on for a pick only if its toolchain check passed on this architecture
# (QF32_LANE_SUM_CHECKED); any other pick with the fixed-point exp2 gets lowering rule lane_sum off, as before (arch_pick.lowering_disable).
# The check: every shape of the operator, causal (all-masked chunks) and spike inputs, the exact package compile command, sums against a float64
# reference (sim/unit/check_sm.py); a phone run confirms the pick.
QF32_LANE_SUM_CHECKED = {
    "v79": {
        "softmax:kPPb4u1nt": False,     # dev-fa-gap-v79 sim/unit (A2 kinds 1, 3) and phone x-t10/x-t11 (dev-exp2-derive-v79)
        "softmax:kPRb4u1nt": True,      # dev-fa-gap-v79 sim/unit A2 kinds 1, 3
        "softmax:kRPb4u1nt": True,      # dev-fa-gap-v79 sim/unit A2 kinds 1, 3
        "softmax:kRRb4u1nt": True,      # dev-fa-gap-v79 sim/unit, all 9 shapes, kinds 1, 3 (chk-r-*)
        "fad_exp:nPb4u1nt_k": False,    # dev-allops-fix2 sim/unit (rows 2/3 of a quad ~2^106) and phone
    },
}
# Compiler-level trigger (diagnostic, dev-fa-gap-v79 sim/unit/bisect.sh, LLVM -opt-bisect-limit on the package compile of kPPb4u1nt S960): the
# first pass after which the sums are wrong is the pre-RA "Machine Instruction Scheduler" on the inlined partial-row softmax worker
# (softmax_worker_<n>_callback); the same compile with -mllvm -enable-misched=false is right.  No source-level form is known that avoids it
# in general, hence the per-variant check above.

# reason (2026-12-22 dev-fa-gap-v79-20261222, nubia v79 phone, session g-a1): phone price of the derived block variants, i.e. the whole-kernel
# time with this variant and everything else as the current pick (FA prefill: fa_range plan, layout_q nRb32u1t, layout_v nRb32u1t_z,
# convert_out nRb2u2twdk), geomean of the lowest process medians (3 processes) over S960 H32 KVH8 (gqa 4: the w4 path), S512 H16 KVH8 and
# S1024 H12 KVH2 (gqa 2 / 6: the w2 path), dense and causal masks.  Each variant generated with the lowering rules arch_pick.lowering_disable
# gives it here ("lane_sum": whether the qf32 lane sums were on).  Used by arch_pick.priced_pick; a price measured under another lowering than
# the one the rules give now is not used.  The earlier pick (kPPb4u1at -> twin kPPb4u1nt) came from v81 / derive3 prices that did not
# include kRRb4u1nt (unpriced there) and were taken with the 'a' exp2.
BLOCK_PRICE = {
    "v79": {
        "softmax": {
            "kRRb4u1nt": dict(us=794.0, lane_sum=True),
            "kRPb4u1nt": dict(us=822.1, lane_sum=True),
            "kPRb4u1nt": dict(us=925.7, lane_sum=True),
            "kPPb4u1nt": dict(us=926.6, lane_sum=False),
        },
    },
}

# reason (2026-12-22 dev-gdn-p4-20261222, nubia v79 gp960): a per-row operand read as a SCALAR load from VTCM (H.broadcast(x[i]) of a VTCM
# row: one scalar load + splat per row) stalls the scalar pipe of the row loop; taken from a vector register lane (R20 'l': the row vector
# loaded once per 64 rows) or loaded once before the row loop (R36 'h': an operand whose index is the same for every row) it does not.
# A row operand that is reloaded every row from a buffer the loop also stores to may alias that store for the compiler and keeps the
# software pipeliner off the loop (gdn_dc: loop0 not pipelined, constants reloaded from the stack; hoisted: pipelined as the hand kernel).
# Measured (phone, single site in the same program): p4 +586 -> +51 us ('l'), dc +221 -> +17 us ('h').  The register-operand twin computes
# the same values in the same order (host check per twin), so it is preferred whenever it exists and passed (arch_pick.register_twin).
# Holds for every HVX architecture of this project (scalar VTCM load latency; v79 measured, v81 / v85 assumed).
REGISTER_ROW_OPERAND = True

# reason: the Hexagon LLVM pre-RA scheduler fills 4-slot VLIW packets by interleaving independent dependence chains; the U*B unit chains of
# a batch are independent, so they are taken to be at their peak together.  Toolchain behaviour assumed by the device layer, not proven.
INTERLEAVE_UNITS = True
# Constants (splats of the equations and of the primitives) in the register bound.  Counting them (the strict bound) excludes 80 of the
# 84 softmax variants that were wrong on the phone (qf32 state spilled), but also 4 that were right (aPRb4u1n*, aRRb4u1n*: 33 > 32, the
# exp2 'neg' lowering's one extra splat).  Whether the allocator keeps or rematerialises a splat is a decision of the toolchain that the
# device layer does not model, so the legality bound does NOT count them (weak bound: excludes no correct variant); the strict count is
# reported with every descriptor (regs_strict / fits_strict) as a ranking hint.
CONSTS_OCCUPY = False

# ---------------------------------------------------------------- caller resources (R23): the HexTile storage plan of a function (2026-12-20 derive3)
# reason: these are the numbers and the policy of the HexTile backend (tilelang/hexagon/frontend/storage_plan.py, parser.py) and of the region
# outliner, i.e. of the toolchain the blocks are compiled by; they are not consequences of the equations.
STACK_DEFAULT = 8192          # temporaries' budget of a function without H.stack_budget
STACK_BUDGET_RANGE = (8192, 65536)   # H.stack_budget(bytes) accepts this range (per function, opt-in)
STACK_EXPLICIT_MAX = 32768    # explicit local_vector_array bytes of one function (compile error above)
STACK_TEMP_MAX_ELEMS = 4096   # a temporary with more elements is never on the stack
STACK_PLAN = "greedy, smallest first, sum without reuse"   # what does not fit into the budget goes to DDR
STACK_ROUND = 128             # vector temporaries of 32/64/128 elements are rounded up to whole 128-byte registers
DDR_ARRAY_BLOCKS_OUTLINE = True   # a DDR array takes &hx_ddr_next, which refuses every region_outline of the function

# ---------------------------------------------------------------- transposes (2026-12-21 derive-allops2)
# reason: HexTile convert_layout of a transposed view (src.transpose(1, 0)) is one data-movement primitive of the toolchain: it moves 32 x 32 blocks
# (TRANSPOSE_UNIT) with a register network (rule tile_word_transpose: the word shuffle network, self_hvx_shuffle_words stages; else the default
# lowering).  Which (source format, destination format, width) pairs it accepts and which networks it offers are facts of the backend, not of the
# equations.  The block (which rows, which columns, which thread) is derived.
TRANSPOSE_UNIT = 32
TRANSPOSE_NETWORKS = {("row", "tile", "float16"): ("word_shuffle", "default"), ("row", "row", "float16"): ("default",),
                      ("row", "row", "float32"): ("default",)}
# reason: both networks move a 32 x 32 block of words with log2(32) = 5 rounds of a word shuffle over 32 registers (word_shuffle: self_hvx_shuffle_words
# stages; default row -> weight tile: self_hvx_rows32_to_weight_tiles, five vshuff rounds; row -> row: the same shuffle stages in the generated C).  No
# measured difference is known, so the screen cannot rank them (equal cost); the device order above is the tie order (row -> tile: the word network
# first, the network of the existing transposed moves of the FA kernels).  The phone decides (d column).
TRANSPOSE_STAGES = {"word_shuffle": 5, "default": 5}

# ---------------------------------------------------------------- lane-count masks (2026-12-21 derive-allops3, R31)
# reason: HexTile H.keep(x, count, fill=c) is one predicate + mux of the toolchain (vsetq / vmux on a 64-lane float16 register; R9 uses it for the
# columns behind the valid ones); the lane order of the row layout is the column order.  Available for float16 registers; a float32 value of 64
# columns is a register pair whose keep is not used by any lowering here, so it is not offered.
LANE_KEEP_TYPES = ("float16",)

# ---------------------------------------------------------------- pair stores (2026-12-21 derive-allops3, R29)
# reason: HexTile H.copy(dst=<two float32 rows>, src=<float16 tile pair>, cast="float32", numeric="unpack_pair_f16_f32") is one data-movement primitive of
# the toolchain: both rows of a tile register pair are widened (exact float16 -> float32) and written straight into two destination rows (the
# lowering proves adjacent even source rows and tile-aligned columns; a destination that is not one contiguous slice falls back to per-row stores
# inside the same primitive, hexagon/AGENTS.md "unpack_pair").  Which (source format, source width, destination format, destination width)
# moves it offers is a fact of the backend, not of the equations.
PAIR_STORES = {("tile", "float16", "row", "float32"): "unpack_pair_f16_f32"}
# reason: the destination of a pair store is written as one slice [a:a + 2] of the FIRST leading dimension (the HexTile copy takes a region of its
# destination buffer; rows of a pair that differ in another dimension are not one region)
PAIR_STORE_DIM = 0

# ---------------------------------------------------------------- float16 minimum (2026-12-21 derive-allops3, R32)
# reason: the register lowering of HexTile (tilelang/hexagon/frontend/vector_lower.py, rule_prefix_unit.py) has an element-wise min for float32 only;
# float16 min exists only inside H.clamp(x, lo, hi, numeric="hvx_minmax") = max(lo, min(hi, x)) (self_hvx_min_f16 / self_hvx_max_f16).  A bare float16
# H.min falls back to a scalar lane loop with a local array (on the GDN worker it lands in the DDR workspace, dev-derive-allops3 trials).  The
# numeric hvx_minmax leaves the sign of min(+0, -0) and NaN inputs unspecified.  tw_gen renders max(min(x, hi), lo) (constant lo <= hi) as one
# clamp and drops variants with any other float16 min.
F16_MIN = ("clamp", "hvx_minmax")

# ---------------------------------------------------------------- integer division in the index (2026-12-21 derive-allops3, R34)
# reason: the Hexagon core has no integer divide instruction: a division / modulo by a value known only at run time is a call of the toolchain's
# __hexagon_divsi3 / __hexagon_modsi3 (tens of cycles on the scalar unit).  Simulator (diagnostic, dev-derive-allops3 sim/fa-S0-*): the FA prefill
# store of the pair-store variant spends ~108 cycles more per bundle than the same stores with the quotient and remainder as two loop counters
# (one i % n and one i // n per bundle).  Priced as INDEX_DIV_BUNDLES extra bundle overheads (feature 'bundle') per run-time division in the
# leading indices of a bundle; applied to the pair-store family (R29) and its row-split twin (R34) only, so that the scores of the earlier
# families stay as they were (their variants carry the same divisions and are not compared with a split twin).
INDEX_DIV_BUNDLES = 1.0

# ---------------------------------------------------------------- reciprocal square root (2026-12-22 qwen35-ops-a)
# reason: the device has no vector square root of its own: the self library (hexagon/library/self/include/self/*.h) has no sqrt / rsqrt routine
# and the HexTile register lowering (tilelang/hexagon/frontend/vector_lower.py) offers exp, log and inverse only.  rsqrt exists on the device
# only as the float32 composition of its two natural primitives (EXP_TYPES, LOG_TYPES): rsqrt(x) = exp(-0.5 * log(x)); equal to 1 / sqrt(x)
# up to the rounding of the two primitives for finite x > 0 (log(+0) = -inf gives +inf, as 1 / sqrt(+0)).  The equations write rsqrt(x);
# graph.py and tw_gen expand it to RSQRT_FORM when they read the equations, so its legality, registers and price are those of exp and log.
RSQRT_TYPES = ("float32",)
RSQRT_FORM = "exp(log({}) * -0.5)"

# ---------------------------------------------------------------- device rules (rules that do not follow from the general part)
DEVICE_RULES = {}
