"""Names used by the serial programs in examples/*.py.  They exist so that an example file imports and runs as plain Python; the
programs themselves are read from the source (tw_llm/steps/serial_front.py, tw_llm/common.py), never executed.

    kernel      decorator of the serial program (a plain function: loops and block calls in serial order)
    prev(x)     inside a call: the value of x from the chunk before (for the first chunk: the value written before the loop)
    loops       for x in heads(n) | chunks(length, size) | windows(...) | items(...) | each(n) | tiles(length, "size") | tokens(n)

The blocks a serial program calls are defined in the same file: @block (equations, tw_front/lang.py) or @vector / @matrix / @transfer / @main
(formulas of a block that keeps its implementation, lang.py).
"""


def kernel(fn): return fn


def _loop(*a, **kw):
    raise TypeError("a serial program is read, not run")


prev = heads = chunks = windows = items = each = tiles = tokens = _loop
