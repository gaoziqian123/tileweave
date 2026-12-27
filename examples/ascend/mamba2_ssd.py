"""Per-group logical SSD scan. Chunk length L is frozen independently per shape."""
@kernel
def mamba2_ssd(X, DT, A, B, C, bias, S0, mask, Y, state):
    for t in steps(T, L):
        d = step(DT[t], bias)
        prefix = scan(d, A)
        cb = product(C[t], B[t])
        mat = causal(prefix, cb, mask)
        dx = scale(X[t], d)
        wx = weight(dx, prefix)
        local = diagonal(mat, dx)
        inc = increment(wx, B[t])
        history, state = carry(inc, prefix, S0, prev(state))
        off = project(C[t], history)
        Y = merge(local, off, prefix)


@block
def step(DT, bias):
    d = softplus(DT + bias)


@block
def scan(d, A):
    prefix = cumsum(d * A)


@matrix
def product(C, B):
    cb = fp16(C) @ transpose(fp16(B))


@block
def causal(prefix, cb, mask):
    mat = exp(rows(prefix) - cols(prefix) + mask) * cb


@block
def scale(X, d):
    dx = X * d


@block
def weight(dx, prefix):
    wx = dx * exp(last(prefix) - prefix)


@matrix
def diagonal(mat, dx):
    local = fp16(mat) @ fp16(dx)


@matrix
def increment(wx, B):
    inc = fp32(transpose(fp16(wx)) @ fp16(B))


@block
def carry(inc, prefix, S0, state):
    history = first_or_previous(S0, state)
    state = inc + history * exp(last(prefix))


@matrix
def project(C, history):
    off = fp16(C) @ transpose(fp16(history))


@block
def merge(local, off, prefix):
    Y = fp32(local) + fp32(off) * exp(prefix)
