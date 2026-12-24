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
                                                                                       # sums (block-gen phone; spill.py)
    # float32 row sum (2026-12-21): self_hvx_add_f32 into an IEEE float32 state of 64 lanes (two registers per row); a stored IEEE register comes back
    # unchanged, so the state is not bound to registers; finish: one add and the rotate-add tree (no splat constants)
    "sum_j:float32": dict(consts=(), temps=2, state=2),
    # R47: self_hvx_mpyacc_f32_f16 into a pair of IEEE float32 registers per row (v79 and later: one instruction)
    "sum_j:mulw": dict(consts=(), temps=0, state=2),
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
# reason (2026-12-23 par-20261223/gdnpre, hexagon-sim v79): the row-pair form of a triangular solve (R49, "sums" = "pair") stores qf32 states in memory between
# the statements of its loops.  Built with -mllvm -disable-handle-qfp it passed the package check; without the option one element of a random solve came out
# as 4.0 instead of about 0.  The cause is not known, so the form needs the option.  {architecture: {(field of a variant, value): options of hexagon-clang}};
# read by tw_kernel/derived.py options(): a schedule file that uses such a variant must say in BUILD that its package is compiled so.  v81: no difference seen.
NEEDS_OPTIONS = {"v79": {("sums", "pair"): ("-disable-handle-qfp",)}}
# Known besides (2026-12-22 dev-exp2-derive-v79, dev-fa-gap-v79): on v79 with -disable-handle-qfp the pre-RA machine scheduler can break the qf32 lane sums of a block with the
# fixed-point exp2; which variant is hit depends on the code around it (softmax kPPb4u1nt was, its three twins were not).  No rule over a field of the variant separates them, so
# there is none here: a variant that computes wrong numbers on the phone is not taken (tw_pick/pick.py), and the whole kernel is checked on the phone again.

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
