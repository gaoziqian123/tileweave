"""Names used by the serial programs in examples/*.py.  They exist so that an example file imports and runs as plain Python; the
programs themselves are read from the source (tw_llm/steps/serial_front.py), never executed.

    kernel                      decorator of the serial program (a plain function: loops and block calls in serial order)
    vector / matrix / transfer  declaration of a block that runs on the vector workers, the matrix engine, or DMA; keyword arguments are
                                data for the solver and the generator (call=, work=, source=, unused=)
    buffer(...)                 declaration of an on-chip buffer (shape, dtype, layout and options, or the kind of a lag-program buffer)
    prev(x)                     inside a call: the value of x from the chunk before (for the first chunk: the value written before the loop)
    loops                       for x in heads(n) | chunks(length, size) | windows(...) | items(...) | each(n) | tiles(length, "size") | tokens(n)
"""


class _Decl:
    def __init__(self, kind, **kw):
        self.kind, self.kw = kind, kw

    def __call__(self, *a, **kw):
        raise TypeError("a serial program is read, not run")


def vector(**kw): return _Decl("vector", **kw)
def matrix(**kw): return _Decl("matrix", **kw)
def transfer(**kw): return _Decl("transfer", **kw)
def buffer(*a, **kw): return (a, kw)
def kernel(fn): return fn


def _loop(*a, **kw):
    raise TypeError("a serial program is read, not run")


prev = heads = chunks = windows = items = each = tiles = tokens = _loop
