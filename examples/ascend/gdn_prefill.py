"""Chunk equations for the Ascend GDN benchmark, normalized Q/K, scale one."""
@kernel
def gdn_prefill(q, k, v, g, beta, s0, o, fs):
    for t in steps(S, 64):
        gs = cumsum(g[t])
        a = kkt(k[t], beta[t], gs)
        inverse = solve(a)
        w, u = wy(k[t], v[t], beta[t], gs, inverse)
        history, nv, fs = h(k[t], w, u, gs, s0, prev(fs))
        o = output(q[t], k[t], nv, history, gs)


@block
def cumsum(g):
    gs = prefix_sum(g)


@matrix
def kkt(k, beta, gs):
    a = strict_lower(rows(beta) * exp(rows(gs) - cols(gs)) * (k @ transpose(k)))


@matrix
def solve(a):
    inverse = unit_lower_inverse(a)


@matrix
def wy(k, v, beta, gs, inverse):
    w = inverse @ (rows(beta * exp(gs)) * k)
    u = inverse @ (rows(beta) * v)


@matrix
def h(k, w, u, gs, s0, fs):
    state = first_or_previous(s0, fs)
    history = fp16(state)
    nv = u - w @ history
    fs = exp(last(gs)) * state + transpose(rows(exp(last(gs) - gs)) * k) @ nv


@matrix
def output(q, k, nv, history, gs):
    scores = lower(exp(rows(gs) - cols(gs)) * (q @ transpose(k)))
    o = (rows(exp(gs)) * q) @ history + scores @ nv
