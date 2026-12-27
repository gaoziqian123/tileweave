"""One AIV softmax panel. Read as a TileWeave serial program."""
@kernel
def fa_strip(SP, M, Alpha, Z):
    for row in steps(Rows, 16):
        x = load(SP[row])
        score = unpack(x)
        prob, M, Alpha = body(score, M[row])
        Z = sum(prob)
        y = pack(prob)
        SP = store(y)


@transfer
def load(SP):
    x = SP


@block
def unpack(x):
    score = fp32(x)


@block
def body(score, old):
    scaled = score * (128 ** -0.5)
    M = max(old, max_j(scaled))
    Alpha = exp(old - M)
    prob = exp(scaled - M)


@block
def sum(prob):
    Z = sum_j(prob)


@block
def pack(prob):
    y = fp16(prob)


@transfer
def store(y):
    SP = y
