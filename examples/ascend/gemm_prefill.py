"""One logical output tile. W is [N,K] before host layout preparation."""
@kernel
def gemm_prefill(A, W, C):
    acc = 0
    for k in steps(K, 256):
        a, b = load(A[:, k], W[:, k])
        for j in steps(Panel, 64):
            left, right = move(a[:, j], b[:, j])
            acc = mma(left, right, prev(acc))
    C = fix(acc)


@transfer
def load(A, W):
    a, b = A, W


@transfer
def move(a, b):
    left, right = a, b


@matrix
def mma(left, right, acc):
    acc = acc + left @ transpose(right)


@transfer
def fix(acc):
    C = fp16(acc)
