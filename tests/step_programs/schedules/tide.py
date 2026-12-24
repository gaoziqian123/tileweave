"""Data of the made-up step program tide.py (tests/test_step_kernel.py): the prices are no measurements."""
GROUP = 3
LENGTH = dict(max=1024, default=256)
PRICES = {"first": 2.0, "left": 3.0, "right": 1.0, "flow": 3.0}
FORM_PRICES = {"resident_step": 0.30, "stepjob_step": 0.62, "dma_submit": 0.12, "call": 5.0}
SHAPES = [256]
STACK = 32768
KERNEL = {
    "tensors": {"X": ("f32", "length", 8, 64), "W": ("f32", "length", 8), "Z0": ("f32", 8, 64, 64), "Y": ("f32", "length", 8, 64), "Z1": ("f32", 8, 64, 64)},
    "workers": 3,
}
TWO_SLOTS = ("w",)
