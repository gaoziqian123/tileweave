"""Channelwise gate and scaled readout. Short sequence recurrence."""
@kernel
def kda_prefill(q, k, v, g, beta, s0, o, sf):
    for t in steps(S, 1):
        faded = decay(s0, prev(sf), g[t])
        delta = predict(k[t], v[t], beta[t], faded)
        sf = update(faded, k[t], delta)
        o = readout(q[t], sf)


@block
def decay(s0, sf, g):
    faded = rows(exp(g)) * first_or_previous(s0, sf)


@block
def predict(k, v, beta, faded):
    delta = beta * (v - k @ faded)


@block
def update(faded, k, delta):
    sf = faded + outer(k, delta)


@block
def readout(q, sf):
    o = (128 ** -0.5) * (q @ sf)
