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

# ---------------------------------------------------------------- device rules (rules that do not follow from the general part)
DEVICE_RULES = {}
