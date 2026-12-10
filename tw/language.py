"""Surface language W.  Input files are parsed from source (like the H frontend),
never executed; these definitions only make an input file importable."""


def _source_only(*_args, **_kwargs):
    raise TypeError("TileWeave inputs are source declarations; run tw.build, not the function")


def kernel(function=None, marks=None):
    """Entry written with serial semantics.

    marks "param"   diagnostic switch: when the named entry parameter is non-zero the generated entry
                    calls H.profile_mark(n) after every scheduled event (block run, submit, wait),
                    n counting the events in the order they are emitted; mark 0 precedes the first."""
    return function if function is not None else (lambda f: f)


def buf(dtype, layout, shape, init=None, storage="vtcm"):
    """Declares a buffer: element type, layout constant, and its shape.  Owned by a vector block: the shape is a
    lambda over the block's formals.  Field of an entry table: the shape is a tuple; a ring axis may be written
    `loop.slots` (slot count derived from the schedule) and a lane axis `loop.lanes` (largest lane count); a
    literal there is the author's override and is checked against the derived value."""
    return dict(dtype=dtype, layout=layout, shape=shape)


def record(**fields):
    """Several buffers reached as one H.record.  In `scratch=`: worker-private storage.  As an entry statement
    `b = W.record(...)`: the kernel's buffer table; blocks take `b` and declare the fields they touch."""
    return fields


def fragment(**declarations):
    """H code run by the coordinator (design 1.3, raw H fragment).  Same declarations as
    block; the body is inlined at the call, the generator only orders it."""
    return block(**declarations)


def tile_layout(order="row", inner_transpose=False, padded=False):
    """HMX tile layout of a buffer; the physical strides follow from its shape and slots."""
    return dict(order=order, inner_transpose=inner_transpose, padded=padded)


def block(out=None, scratch=None, reads=(), writes=(), updates=(), work=None, threads=None, tail="shared", pad_tail=(),
          engine="workers", protocol=()):
    """Vector block: the body is an H worker.
    out     {formal: buf}   buffers the block produces (returned to the caller, in order)
    scratch {formal: buf}   worker-private storage, never visible to other blocks
    writes  (formal, ...)   formals bound to an external tensor region the block writes
    updates (formal, ...)   formals bound to a state the block reads and rewrites in place
    work    lambda          work items per call (cost-model feature only)
    threads lambda          thread count as a function of nworkers and scalar formals
    tail    "shared"|"split"  split: separate call sites for full and short tiles
    pad_tail (formal, ...)  outputs zero-filled before a call on a short tile; "out@arg" limits it to a short
                            tile behind scalar argument `arg` (the worker pads the other axes itself)
    A block that takes an entry table names table fields instead of formals in reads= / writes= / updates=,
    optionally with a constant region ("inv[32:64, :32]"); the generator checks them against the body.
    engine  "hmx_thread": the worker runs on the matrix thread next to the vector workers
    protocol (field, ...)  fields whose concurrent use the worker code synchronises itself (stream blocks)"""
    def decorate(function):
        return function
    return decorate


tiles = each = steps = fetch = store = matmul = state = group = batch = reserve_vtcm = _source_only
lane = threads = None      # inside a lane loop: the lane index of a per-lane statement / the lane count
scratch = None             # in a task of `with W.tasks(...)`: the scratch lane of the thread running the task
tasks = _source_only       # `with W.tasks(name, reads=, writes=, updates=)`: per-lane tasks independent of each other
