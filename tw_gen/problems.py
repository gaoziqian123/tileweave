"""Inputs of the generator: equations, formats, lengths, signatures, one problem dict per vector block; gen.py never looks at the name of a problem.

P is built when this module is imported: every @block of examples/hexagon/*.py (the equations of the operator's vector blocks, written with tw_front/lang.py)
and of tw_gen/extra_blocks.py (blocks no example program calls) translated by lang.translate.  A block that several examples use (a transpose, a
layout map) is written in each of them; the translations must agree.
The key of a problem is the name of its @block function.  The format of a problem dict:

eqs      one equation per line over the row axis i and the column axis j.  max_j / sum_j mark reductions; where(c, x, -inf): an excluded element.  y = x is a copy.
axes     i, j: (valid length, full length or None, the valid (i) or full (j) length is a multiple of).  Vectors run along j
tensors  name in the equations -> T(parameter, element type, format, index of the leading dimensions as a function of i, ...)
           format   row: rows of consecutive elements | tile: 32 x 32 tiles, two rows interleaved | vec: one element per row | diag: diagonal tiles
           pad_i    what the rows behind the valid ones may hold: "any": any finite value (a tile or diag buffer: up to the next multiple of 32, the height HMX reads; other formats: not written
                    at all is allowed) | 0: must be 0 up to the next multiple of 32 | None: must not be touched
                    | "kept": the CALLER keeps the rows behind the valid ones finite (e.g. fills the buffer once); the block may write finite values up to the end of
                    its last bundle (B divides 32) and computes nothing else there (2026-12-21 sched-allops-fix: no rows up to 32 that HMX would read anyway)
           pad_j    the same for columns up to the full length: 0 | None
           init     first value of a state
           absent   the tensor is optional; when the caller passes None every element is this value
state    old name -> new name (updated in place)
facts    compile-time integers -> what they are divisible by
temp     private buffer: (parameter, rows per thread); first index is the thread, rows of the full length
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _d in (ROOT / "tw_front", Path(__file__).resolve().parent):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
from problem_types import T  # noqa: E402,F401
import lang  # noqa: E402

LOG2E = 1.4426950408889634
EXAMPLES = ROOT / "examples/hexagon"
EXTRA = Path(__file__).resolve().parent / "extra_blocks.py"


def blocks_of(path):
    """{problem name: @block} of one example file"""
    spec = importlib.util.spec_from_file_location("example_" + path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return {k: v for k, v in vars(m).items() if isinstance(v, lang.Block)}


def build(examples=EXAMPLES):
    P, origin = {}, {}
    for f in sorted(Path(examples).glob("*.py")) + [EXTRA]:
        for k, b in blocks_of(f).items():
            p = lang.translate(b)
            if k in P and P[k] != p:
                raise lang.BlockError(f"{f.name}: block {k} differs from the one in {origin[k]}")
            P.setdefault(k, p)
            origin.setdefault(k, f.name)
    return P, origin


P, ORIGIN = build()
