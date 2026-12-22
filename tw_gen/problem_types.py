"""The tensor descriptor of a problem dict (tw_gen/problems.py); its fields are described there."""
from dataclasses import dataclass


@dataclass(frozen=True)
class T:
    param: str
    dtype: str
    fmt: str
    index: tuple = ("i",)
    pad_i: object = None
    pad_j: object = None
    init: float = None
    layout: str = None          # parameter that holds the layout object, if the buffer does not carry it
    absent: float = None        # optional tensor (the caller may pass None): the value it stands for when absent
    view: str = None            # "T": a transposed view -- element (i, j) of the block is element (j, i) of the buffer (2026-12-21, tw_derive transpose.py)
