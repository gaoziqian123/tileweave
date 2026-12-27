"""Single-token update. Gate is one log-decay per head."""
@kernel
def gdn_decode(q, k, v, g, beta, s0, o, sf):
    for t in steps(S, 1):
        faded = decay(s0, g[t])
        delta = predict(k[t], v[t], beta[t], faded)
        sf = update(faded, k[t], delta)
        o = readout(q[t], sf)


@block
def decay(s0, g):
    faded = exp(g) * s0


@block
def predict(k, v, beta, faded):
    delta = beta * (v - k @ faded)


@block
def update(faded, k, delta):
    sf = faded + outer(k, delta)


@block
def readout(q, sf):
    o = q @ sf
