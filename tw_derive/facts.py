"""GENERAL facts given by hand: algebra of the operations and the search grid.  No device fact is here (those are in device_hexagon.py).

Everything else in tw_derive follows from the equations and formats of problems.py, these laws and the device layer.
"""
import device_hexagon as D  # noqa: F401  (re-exported for old callers: F.D)

# ---- algebra of the operations (laws of real arithmetic / IEEE selection; not of a machine)
SELECTIONS = ("max", "where")      # the result is one of the operands: a set of values is closed under them
MONOIDS = {"max_j": dict(identity=float("-inf"), assoc=True, comm=True, idem=True),
           "sum_j": dict(identity=0.0, assoc=True, comm=True, idem=False)}
# identity / absorbing laws used to fold a constant operand (R18); each is exact for every float operand including +-inf
IDENTITY = {"add": (0.0, "both"), "sub": (0.0, "right"), "mul": (1.0, "both")}
MAPS = ("add", "sub", "mul", "max", "where", "exp2", "inv", "copy")      # element-by-element: commute with any permutation of the elements

# ---- search grid (not a legality rule)
GRID_U = (1, 2, 4, 8, 16)          # column groups per turn: powers of two (a non-power needs no new rule, only a remainder loop)
SPLITS = ("turn", "share")         # the two ends of the block-cyclic family p -> (p div b) mod T: b = 1 (cyclic), b = ceil(n / T) (block)
