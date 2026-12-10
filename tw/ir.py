"""Intermediate representation shared by the passes."""
from __future__ import annotations

import ast
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Kind:
    name: str
    sync: bool
    engine: str
    submit: str | None = None
    wait: str | None = None


# Design section 3.1.  A nested loop is scheduled in its parent as one synchronous item.
KINDS = {
    "vector": Kind("vector", True, "workers"),
    "matrix": Kind("matrix", False, "hmx", "hmx_submit", "wait_hmx"),
    "fetch": Kind("fetch", False, "dma", "dma_submit", "wait_dma"),
    # a worker on the matrix thread that runs alongside the vector workers (H.hmx_run)
    "stream": Kind("stream", False, "hmx_thread", "hmx_run", "wait_hmx_run"),
    "store": Kind("store", False, "dma", "dma_submit", "wait_dma"),     # VTCM -> external tensor
    "coord": Kind("coord", True, "coordinator"),                        # scalar statement, state init, fragment
    "loop": Kind("loop", True, "coordinator"),
    # Reserved for GDN / Mamba2: several products issued as one batch (with H.hmx_batch).
    # A way of issuing matrix blocks; no input spelling and no emission yet.
    "matrix_batch": Kind("matrix_batch", False, "hmx", "hmx_submit", "wait_hmx"),
}
# Compiler workspace bound (lowering-manifest conservative_workspace_bytes): every VTCM
# allocation may lose up to ALIGN_SLACK bytes; a kernel that submits HMX products owns
# one persistent scale pool, itself an allocation.
ALIGN_SLACK = 2047
HMX_POOL_BYTES = 65536
# Hardware rule: layout of an HMX product (design 2.4), as an H expression.
MATMUL_OUT_LAYOUT = 'H.layout.tile32(zip=2, tile_order="row")'
ROW_LAYOUT = "H.layout.row_major()"
VTCM_BYTES = 8 * 1024 * 1024
DTYPE_BYTES = {"float16": 2, "float32": 4, "int32": 4}
DDR_ALIGN_SLACK = 127
HMX_JOB_POOL_BYTES = 8192      # DDR job slots of the HMX queue (lowering manifest: hx_hmx_jobs_pool)


@dataclass
class Dim:
    """One buffer axis.  tile=None: static extent `size`.  Otherwise the axis follows
    tile loop `tile`: extent is that loop's tile size, valid length is its `.valid`."""
    size: str | None
    tile: str | None = None


@dataclass
class Axis:
    tile: str | None = None
    lo: str | None = None
    hi: str | None = None
    index: str | None = None      # a single position: the axis disappears

    def dim(self):
        if self.tile:
            return Dim(None, self.tile)
        if self.hi is None:
            raise ValueError("a non-tile slice axis needs an explicit upper bound")
        return Dim(self.hi if self.lo in (None, "0") else f"{self.hi} - {self.lo}")


@dataclass
class Slice:
    tensor: str
    axes: list


@dataclass
class Part:
    """Region of a declared buffer: the constant intervals of its sliced axes (None: unknown bound)."""
    intervals: list

    def disjoint(self, other):
        if len(self.intervals) != len(other.intervals):
            return False
        for (lo1, hi1), (lo2, hi2) in zip(self.intervals, other.intervals):
            if None not in (lo1, lo2) and ((hi1 is not None and hi1 <= lo2) or (hi2 is not None and hi2 <= lo1)):
                return True
        return False


def regions_overlap(a, b):
    """Two accesses of one buffer: whole-buffer accesses always overlap, parts unless provably disjoint."""
    return not (isinstance(a, Part) and isinstance(b, Part) and a.intervals and b.intervals and a.disjoint(b))


@dataclass
class BufDecl:
    formal: str
    dtype: str
    layout: str
    shape: ast.Lambda
    init: str | None = None


@dataclass(eq=False)
class BlockDef:
    name: str
    node: ast.FunctionDef
    formals: list
    out: dict
    scratch: dict             # formal -> BufDecl | {field: BufDecl} (a record)
    writes: tuple
    work: ast.Lambda | None
    updates: tuple = ()       # formals read and written in place (state)
    threads: ast.Lambda | None = None
    tail: str = "shared"      # "split": one call site for full tiles, one for the short tile
    inline: bool = False      # fragment: H code run by the coordinator
    pad_tail: tuple = ()      # outputs zero-filled before a call on a short tile
    fields: dict = field(default_factory=dict)   # "reads" | "writes" | "updates" -> fields of a declared table
    engine: str = "workers"   # "hmx_thread": the worker runs on the matrix thread (H.hmx_run)


@dataclass(eq=False)
class Loop:
    var: str
    extent: str
    items: list = field(default_factory=list)
    parent: "Loop | None" = None
    mode: str = "tiles"       # "tiles" | "each" | "root"
    exact: bool = False       # author states the extent is a whole number of tiles
    lanes: bool = False       # lane tile: tile size = thread count, the valid length is the lane count
    steps: str | None = None  # step axis: `steps` outer iterations x the lane tiles of `extent`, flattened into one loop
    kind = KINDS["loop"]

    @property
    def name(self):
        return f"loop:{self.var}"

    def chain(self):
        """Enclosing loops, outermost first, without the kernel body itself."""
        if self.mode == "root":
            return []
        return (self.parent.chain() if self.parent else []) + [self]


@dataclass(eq=False)
class Inst:
    """One block instance (design 3.2)."""
    name: str
    kind: Kind
    callee: BlockDef | None
    args: list            # ("buf", name) | ("view", name, ast) | ("slice", Slice) | ("scalar", ast.expr)
    kwargs: dict
    outs: list
    loop: Loop | None
    line: int
    expr: object = None                           # scalar statement / state declaration payload
    binding: dict = field(default_factory=dict)   # formal -> arg (vector blocks)
    depvars: set = field(default_factory=set)     # loop variables the instance's inputs depend on
    reads: list = field(default_factory=list)     # (name, Slice | Part | None)
    writes: list = field(default_factory=list)
    calls: list = field(default_factory=list)     # destination-form submits issued as one item
    grouping: str | None = None                   # "batch" (one HMX batch) | "group" (one ticket) | "repeat"
    over: tuple | None = None                     # (index name, extent expr): the submit repeated over a plain index
    per_lane: bool = False                        # batch: one batch per lane
    tasks: list = field(default_factory=list)     # task group: calls of per-lane tasks that do not depend on each other
    fields: dict = field(default_factory=dict)    # task group: declared table fields (reads / writes / updates)


@dataclass(eq=False)
class Fusion:
    """Vector blocks of different instances dispatched as one work_run (F1): [(inst, shift)] in execution order."""
    parts: list
    kind = KINDS["vector"]

    @property
    def name(self):
        return "+".join(inst.name for inst, _ in self.parts)

    @property
    def loop(self):
        return self.parts[0][0].loop


@dataclass(eq=False)
class Buffer:
    name: str
    producer: "Inst | None"
    dtype: str
    layout: str
    dims: list
    loop: Loop | None
    role: str = "data"            # "data" | "scratch"
    slots: int = 1
    slot_expr: str | None = None  # None: no slot axis
    readers: list = field(default_factory=list)
    init: str | None = None       # fill value written by the coordinator
    record: str | None = None     # scratch record this buffer is a field of
    ring_loop: "Loop | None" = None   # carried value: one instance per iteration of this loop
    owner: "Loop | None" = None       # loop whose body allocates / initialises it
    tile: dict | None = None          # generated physical tile layout: order, inner_transpose, padded
    declared: bool = False            # field of an entry table: storage declared once, written in place by several blocks
    storage: str = "vtcm"
    writers: list = field(default_factory=list)   # declared buffers: (inst, region)
    axes: dict = field(default_factory=dict)      # declared buffers: axis -> ("ring" | "lane", loop var)


@dataclass
class Program:
    path: str
    h: str
    w: str
    imports: list
    consts: list            # (name, source) module constants, copied to the output
    layouts: dict           # constant name -> H.layout constructor name
    helpers: list           # H functions copied verbatim
    blocks: dict
    name: str = ""
    tensors: list = field(default_factory=list)
    params: list = field(default_factory=list)   # (name, source text, default or None, dynamic)
    root: Loop | None = None
    insts: list = field(default_factory=list)
    loops: list = field(default_factory=list)
    marks: str | None = None    # entry parameter that switches event marks on (diagnostic)
    reserve: str = ""       # bytes of VTCM reserved ahead of the kernel's own buffers
    fragments: list = field(default_factory=list)
    tables: dict = field(default_factory=dict)      # entry buffer tables: name -> {field: (dtype, layout node, shape node, storage)}
    functions: dict = field(default_factory=dict)   # every module-level function node, by name

    @property
    def items(self):
        return self.root.items


@dataclass
class Event:
    """`op` on instance (c + lead + shift) of `item`, c = current loop iteration."""
    op: str                 # "run" | "submit" | "wait"
    item: object
    shift: int = 0
    lead: str | None = None  # name of the prefetch-distance parameter
    final: bool = False      # exit-only event (emitted after the loop, not in the steady state)


@dataclass
class LoopSchedule:
    loop: Loop
    pipelined: bool
    events: list
    lead: dict              # async item name -> (parameter name, value)
    lag: dict               # item name -> iterations of delay
    notes: list = field(default_factory=list)
    alternative: "LoopSchedule | None" = None   # schedule without delay, used when `condition` is false at run time
    condition: tuple | None = None              # ("period_exceeds", n): the step period is larger than n


class Rules:
    """Which numbered rules took effect in this generation, and which the configuration switched off
    (`"off": ["S15", ...]`, for ablation only: some rules are safety conditions and must not be off in real use)."""

    def __init__(self):
        self.fired, self.off = set(), set()

    def reset(self, off=()):
        self.fired, self.off = set(), set(off)

    def on(self, rule):
        return rule not in self.off

    def fire(self, rule):
        self.fired.add(rule)
        return True


RULES = Rules()
