"""Names used by the serial programs in examples/*.py.  They exist so that an example file imports and runs as plain Python; the
programs themselves are read from the source (tw_kernel/steps/serial_front.py, tw_kernel/common.py), never executed.

    kernel      decorator of the serial program (a plain function: loops and block calls in serial order)
    prev(x)     inside a call: the value of x from the chunk before (for the first chunk: the value written before the loop)
    x[t]        inside a call: the piece of x at the loop variable t
    a, b = 0, 0 start values, given again each time the loop around them comes to this place
    each(n)                 x = 0, 1, .. n - 1, one by one
    steps(length, size)     x = the pieces 0:size, size:2 size, .. of the length; size is a number, or the name of a size that the solver chooses, or
                            left out (the solver chooses, no name needed).  within="r": only the pieces that meet the range r = [start, end), rounded
                            out to grid.  The length may be the variable of a steps loop around it: pieces of the piece
Whether the turns of a loop run side by side, one after the other or in a pipeline is not written: serial_front.loop_kinds and the generators find
it from the values that go from one turn to another.

The blocks a serial program calls are defined in the same file: @block (equations, tw_front/lang.py) or @vector / @matrix / @transfer / @main
(compositions of @block calls, or operations of an engine; lang.py).
"""


def kernel(fn): return fn


def _loop(*a, **kw):
    raise TypeError("a serial program is read, not run")


prev = each = steps = _loop
