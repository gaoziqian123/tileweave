"""One token and one output group of BN consecutive rows of W[N,K]."""
@kernel
def gemm_decode(x, W, y):
    acc = 0
    for k in steps(K, P):
        a, b = load(x[k], W[:, k])
        left, right = move(a, b)
        acc = mma(left, right, prev(acc))
    y = fix(acc)


@transfer
def load(x, W):
    a, b = x, W


@transfer
def move(a, b):
    left, right = a, b


@matrix
def mma(left, right, acc):
    acc = acc + left @ transpose(right)


@transfer
def fix(acc):
    y = fp16(acc[0])
