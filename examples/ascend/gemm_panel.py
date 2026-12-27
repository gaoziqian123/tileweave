"""One 128 x 256 GEMM tile. The final FIX belongs to the epilogue."""
@kernel
def gemm_panel(X, W, Y):
    acc = 0
    for k in steps(K, 64):
        a, b = load(X[k], W[k])
        left, right = move(a, b)
        acc = mma(left, right, prev(acc))
    Y = fix(acc)


@transfer
def load(X, W):
    a, b = X, W


@transfer
def move(a, b):
    left, right = a, b


@matrix
def mma(left, right, acc):
    acc = acc + left @ right


@transfer
def fix(acc):
    Y = fp16(acc)
