"""Long KDA, route B. Keep kf live between KKT and chunk_o."""
@kernel
def kda_prefill_chunk(q, k, v, g, beta, s0, o, sf):
    for t in steps(S, 64):
        gs = chunk_cumsum(g[t])
        l, kf = chunk_scaled_dot_kkt(k[t], gs, beta[t])
        inv = solve_tril(l)
        w, u = wy_fast(k[t], v[t], beta[t], gs, inv)
        states, nv, sf = chunk_h(k[t], w, u, gs, s0, prev(sf))
        o = chunk_o(q[t], k[t], nv, states, gs, kf)


@block
def chunk_cumsum(g):
    gs = prefix_sum(g)


@matrix
def chunk_scaled_dot_kkt(k, gs, beta):
    kf = strip_keys(k, gs)
    l = strict_lower(rows(beta) * channelwise_dot(k, kf, gs))


@matrix
def solve_tril(l):
    p = l @ l
    inv = (I - l) @ (I + p) @ (I + p @ p)


@matrix
def wy_fast(k, v, beta, gs, inv):
    w = inv @ (rows(beta) * exp(gs) * k)
    u = inv @ (rows(beta) * v)


@matrix
def chunk_h(k, w, u, gs, s0, sf):
    state = first_or_previous(s0, sf)
    states = fp16(state)
    nv = u - w @ states
    sf = rows(exp(last(gs))) * state + transpose(exp(last(gs) - gs) * k) @ nv


@matrix
def chunk_o(q, k, nv, states, gs, kf):
    scores = lower(channelwise_dot(q, kf, gs))
    o = ((q * exp(gs)) @ states + scores @ nv) * (128 ** -0.5)
